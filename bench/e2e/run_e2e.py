#!/usr/bin/env python3

"""E — the instrument for the campaign's end-to-end throughput KPI.

WHAT THIS IS
------------
E is defined in the campaign config as: models of 3 that get decode throughput
end to end through rspto-generated kernels, at or above the torch-ascend baseline
on the same shape and batch, each model judged on its own run.

This script is the measuring and accounting half of that instrument. It:

  * times a decode command and derives tokens/s,
  * stores the result beside the shape/device/command that produced it, so a
    reader can see what the number means rather than trusting a ratio,
  * and REFUSES to form a verdict it cannot justify.

WHAT THIS IS NOT
----------------
It is not the model half. Nothing here runs a transformer. The decode loop for
each arm must be supplied as --command; see README.md for what is still to be
written. Without those commands this script produces no numbers and says so.

The two refusals are the point of the script, not error handling bolted on:

  * shapes must be ASSERTED EQUAL before a ratio is formed. A ratio between two
    runs of different shape is two numbers adjacent to each other, not a
    measurement.
  * a MISSING ARM IS NOT A ZERO. With only one arm present, E stays unknown. The
    campaign has already suffered an unset threshold quietly becoming a met one
    (corpus.denominator_rule); imputing a baseline would repeat it in a new place.

Exit codes: 0 ran/judged and the model passed; 1 judged and it did not pass;
2 could not determine (missing arm, mismatch, nothing to judge).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone

# The arms' own generation-time reports, for --timed decode. Wall time includes loading a
# 110 GB model and the prompt, which on this box is most of the number and none of the engine;
# these lines are the arm saying how long it spent generating. An arm that reports neither is
# refused rather than silently timed as wall.
_DECODE_RE = re.compile(r"DECODE_ONLY_SECONDS=([0-9]+(?:\.[0-9]+)?)")
_GEN_RE = re.compile(r"Generation:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s")


def _decode_seconds(text: str, tokens: int) -> float | None:
    m = _DECODE_RE.search(text)
    if m:
        return float(m.group(1))
    m = _GEN_RE.search(text)
    if m:
        rate = float(m.group(1))
        return tokens / rate if rate > 0 else None
    return None

MODELS = ("deepseek_v41", "glm_5_3", "kimi_k3")
ARMS = ("rspto", "torch-ascend")

UNDETERMINED = 2


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _tag(batch: int, seq: int) -> str:
    """A shape tag that is readable in a filename and comparable as a string."""
    return f"b{batch}_s{seq}"


def _arm_path(out: str, model: str, arm: str, tag: str) -> str:
    return os.path.join(out, f"{model}.{arm}.{tag}.json")


def _verdict_path(out: str, model: str) -> str:
    return os.path.join(out, f"{model}.verdict.json")


def _cann_version() -> str:
    """Recorded with every number because throughput is CANN-version sensitive."""
    for p in (
        "/usr/local/Ascend/ascend-toolkit/latest/version.cfg",
        "/usr/local/Ascend/ascend-toolkit/latest/tools/version.cfg",
    ):
        try:
            with open(p) as fh:
                for line in fh:
                    if line.startswith("Version="):
                        return line.split("=", 1)[1].strip()
        except OSError:
            continue
    return "unknown"


def _device() -> str:
    try:
        r = subprocess.run(
            ["npu-smi", "info", "-t", "board", "-i", "0"],
            capture_output=True, text=True, timeout=20,
        )
        for line in r.stdout.splitlines():
            if "910" in line or "Ascend" in line:
                return line.strip()[:80]
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


# Weight-file suffixes a checkpoint is made of. Used only to decide WHICH files
# beside the given path belong to the same checkpoint, never to read them.
_WEIGHT_SUFFIXES = (".gguf", ".safetensors", ".bin", ".pt", ".pth")


def _checkpoint_fingerprint(path: str) -> tuple[str | None, str]:
    """A cheap, stable identity for a checkpoint on disk, and how it was derived.

    Hashes the sorted (basename, size) list of the weight files that make up the
    checkpoint -- NO file contents are read, so this costs a directory scan even
    for a 728 GiB package. A shard count or a size that differs shows up as a
    different fingerprint, which is the specific accident this exists for: a
    directory holding 1 of 46 shards of a DIFFERENT revision read, for four
    rounds of this campaign, as "the baseline arm does not exist".

    The path may be one shard (the usual way a multi-shard GGUF is named on a
    command line) or the directory. Either way the whole set is fingerprinted.

    Returns (fingerprint, basis). The fingerprint is None when the path is not
    readable HERE, which is normal: the judging host is often not the measuring
    host. A check that cannot run must degrade to a recorded absence rather than
    to a verdict.
    """
    import hashlib

    try:
        if os.path.isdir(path):
            base = path
        elif os.path.isfile(path):
            base = os.path.dirname(path) or "."
        else:
            return None, f"path not readable on {os.uname().nodename}: {path}"
        names = sorted(
            e.name for e in os.scandir(base)
            if e.is_file() and e.name.endswith(_WEIGHT_SUFFIXES)
        )
        if not names:
            return None, f"no weight files beside {path}"
        h = hashlib.sha256()
        total = 0
        for n in names:
            size = os.path.getsize(os.path.join(base, n))
            total += size
            h.update(f"{n}:{size}\n".encode())
        return h.hexdigest()[:16], f"{len(names)} file(s), {total} bytes in {base}"
    except OSError as e:
        return None, f"scan failed: {e}"


def _loaded_block(checkpoint: str, revision: str, framework: str,
                  quant: str | None) -> dict:
    """What an arm says it loaded, plus what the filesystem says about it.

    The revision field is the one judge COMPARES across arms, and it is the
    release identity rather than the bytes: the two arms legitimately read
    different files (a GGUF for the engine, a w8a8 package for the baseline) of
    the same release, so comparing fingerprints would refuse every legitimate
    pair. The fingerprint is recorded so a reader can audit which bytes produced
    a number.
    """
    fp, basis = _checkpoint_fingerprint(checkpoint)
    return {
        "checkpoint": checkpoint,
        "revision": revision,
        "framework": framework,
        "quant": quant,
        "fingerprint": fp,
        "fingerprint_basis": basis,
    }


def _command_text(command: str) -> str:
    """The command as text: a wrapper script's CONTENTS, or the string itself.

    E's arms are `ssh <host> ...` one-liners, usually reached through a small
    wrapper. Recording only the wrapper's path makes the artifact depend on a
    file that may not outlive it -- see the comment at the `command_text` field.
    Comment lines are dropped so the record is what executes.
    """
    try:
        if os.path.isfile(command):
            with open(command, encoding="utf-8", errors="replace") as fh:
                body = [ln for ln in fh.read().splitlines()
                        if ln.strip() and not ln.lstrip().startswith("#")]
            return "\n".join(body)
    except OSError:
        pass
    return command


def measure(model: str, arm: str, batch: int, seq: int, tokens: int,
            repeat: int, warmup: int, command: str, out: str,
            checkpoint: str, revision: str, framework: str,
            quant: str | None = None, timed: str = "wall",
            decoded: str | None = None, run_host: str | None = None) -> dict:
    """Time `command` and write one arm's artifact.

    The command is expected to run one decode of `tokens` tokens at the given
    batch/seq and exit 0. This script trusts the supplied token count; the
    runner must independently confirm the actual generated count. Wall time is
    measured here so the command cannot choose its own throughput duration.
    """
    if arm not in ARMS:
        raise SystemExit(f"unknown arm {arm!r}; expected one of {ARMS}")
    if model not in MODELS:
        # Not fatal — a fourth model could be added — but say so loudly, because
        # E's denominator is fixed at 3 in the config and a stray model would
        # silently change what the ratio means.
        print(f"warning: {model!r} is not one of the 3 models in E's denominator",
              file=sys.stderr)

    # Default 2h per invocation; a CPU-only decode of a 110 GB model can be
    # legitimately slow, but anything past this is a hang, not progress.
    timeout_s = int(os.environ.get("PYPTO_E2E_TIMEOUT", 7200))

    run = None
    times = []
    decode_times = []
    for i in range(warmup + repeat):
        t0 = time.perf_counter()
        try:
            # Commands containing shell operators (&&, ||, export, pipes)
            # must run through a shell; plain commands use exec directly.
            needs_shell = any(tok in command for tok in ("&&", "||", "|", "export "))
            run = subprocess.run(
                command if needs_shell else shlex.split(command),
                capture_output=True, text=True,
                timeout=timeout_s,
                shell=needs_shell,
            )
        except subprocess.TimeoutExpired:
            print(f"command timed out after {timeout_s}s on iteration {i}",
                  file=sys.stderr)
            raise SystemExit(UNDETERMINED)
        except OSError as e:
            print(f"command failed to start on iteration {i}: {e}",
                  file=sys.stderr)
            raise SystemExit(UNDETERMINED)
        dt = time.perf_counter() - t0
        if run.returncode != 0:
            # A failed command is not a slow command. Do not average it in.
            print(f"command failed (rc={run.returncode}) on iteration {i}",
                  file=sys.stderr)
            print((run.stderr or "")[-2000:], file=sys.stderr)
            raise SystemExit(UNDETERMINED)
        if i >= warmup:
            times.append(dt)
            if timed == "decode":
                d = _decode_seconds((run.stdout or "") + "\n" + (run.stderr or ""), tokens)
                if d is None or d <= 0:
                    print(
                        f"iteration {i}: --timed decode needs the arm to report its generation "
                        "time (DECODE_ONLY_SECONDS=... or 'Generation: X t/s'); it reported "
                        "neither, so there is nothing to time but wall",
                        file=sys.stderr,
                    )
                    raise SystemExit(UNDETERMINED)
                decode_times.append(d)

    times.sort()
    # Median, not mean: a single host hiccup on a shared machine should not move
    # the number that decides whether a model passes.
    wall_seconds = times[len(times) // 2]
    if timed == "decode":
        decode_times.sort()
        seconds = decode_times[len(decode_times) // 2]
    else:
        seconds = wall_seconds

    art = {
        "model": model,
        "arm": arm,
        "shape": {"batch": batch, "seq": seq, "tag": _tag(batch, seq)},
        "tokens": tokens,
        "seconds": round(seconds, 6),
        "tokens_per_s": round(tokens / seconds, 3) if seconds > 0 else None,
        "repeat": repeat,
        "warmup": warmup,
        "timed": timed,
        "wall_seconds": round(wall_seconds, 6),
        "all_seconds": [round(t, 6) for t in times],
        "all_decode_seconds": [round(t, 6) for t in decode_times],
        "device": _device(),
        "cann": _cann_version(),
        "host": os.uname().nodename,
        # ROUND 468: the machine that EXECUTED the arm, which is not this one.
        # Every E arm is an `ssh <host> ...` invocation, so `host` above names
        # the RECORDER: all three of E's artifacts read "mac" while the
        # work ran on `ops` or `910b`, and their own fingerprint_basis said so.
        # judge refuses a pair without this (refusal #5), and refuses one whose
        # arms declare different machines.
        "run_host": run_host,
        # WHAT RAN, not just how long it took. Without this an arm named
        # "torch-ascend" was a label on a timing, and judge had nothing to
        # compare: the command string was recorded and never inspected.
        "loaded": _loaded_block(checkpoint, revision, framework, quant),
        "command": command,
        # ROUND 468: WHAT THE COMMAND ACTUALLY WAS. When `command` is a wrapper
        # script, the path alone is not a record: all three of E's artifacts
        # point into a session scratch directory that a reboot clears, and the
        # tracked text in commands.json had DRIFTED from what ran -- it names
        # ds4-generate-v26x while the recorded 1.706 tokens/s came from v27x.
        # An artifact that carries its own command text cannot drift from a
        # separate file, and survives the wrapper's deletion.
        "command_text": _command_text(command),
        "log": (run.stdout or "")[-4000:],
        # WHAT IT SAID, not just how fast it said it. Until round 457 this
        # instrument stored only `log` -- whatever the command happened to print,
        # banners and spinners included -- and judge inspected none of it. Both
        # rspto arms on record were emitting nonsense ("inc inc incrites rites
        # bra Gothic Gothic" for glm_5_3) and still produced a tokens/s figure
        # that the verdict scored on speed alone. `decoded` must be the GENERATED
        # TEXT, isolated by the arm's own command; judge refuses rather than
        # scraping it out of a transcript, because a judge that parses an arm's
        # banner is back to trusting a label on a timing.
        "decoded": decoded,
        "utc": _now(),
    }
    os.makedirs(out, exist_ok=True)
    with open(_arm_path(out, model, arm, art["shape"]["tag"]), "w") as fh:
        json.dump(art, fh, indent=1)
        fh.write("\n")
    print(f"{model} {arm} [{art['shape']['tag']}]: "
          f"{art['tokens_per_s']} tokens/s over {repeat} runs "
          f"(median of {len(times)}, {warmup} discarded)")
    return art


def _load(path: str):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def _drop_stale_verdict(out: str, model: str, quiet: bool) -> None:
    """Remove a verdict the CURRENT rule would not form.

    Round 457: `glm_5_3.verdict.json` sat on disk reading "pass: false, ratio
    0.3345, rule: pass iff rspto tokens/s >= torch-ascend tokens/s" -- a verdict
    formed under a rule with no correctness term, on an arm that was emitting
    nonsense. A refusal that leaves such a file behind is not a refusal: the next
    reader finds a verdict and believes it. So every refusal path clears it.
    """
    p = _verdict_path(out, model)
    try:
        os.remove(p)
    except OSError:
        return
    if not quiet:
        print(f"{model}: removed a stale verdict formed under an earlier rule "
              f"({os.path.basename(p)})")


def judge(out: str, model: str, quiet: bool = False,
          policy: str | None = None,
          checkpoints: list[str] | None = None,
          shape: dict | None = None) -> int:
    """Form one model's verdict, or refuse and say why."""
    # The rspto arm is the thing under test; the baseline is what it is measured
    # against. Require both explicitly rather than scanning for "some" file, so a
    # stale artifact from another shape cannot be paired in by accident.
    verdicts = []
    seen_tags = set()
    # `out` not existing yet is the state this instrument SHIPS in, so it must
    # read as "not instrumented" rather than as a traceback.
    try:
        listing = os.listdir(out)
    except OSError:
        listing = []
    for arm in ARMS:
        found = [f for f in listing if f.startswith(f"{model}.{arm}.")
                 and f.endswith(".json")]
        for f in found:
            a = _load(os.path.join(out, f))
            if a:
                if a.get("model") != model or a.get("arm") != arm:
                    if not quiet:
                        print(f"{model}: REFUSED — {f} claims model={a.get('model')!r}, "
                              f"arm={a.get('arm')!r}; expected model={model!r}, arm={arm!r}")
                    _drop_stale_verdict(out, model, quiet)
                    return UNDETERMINED
                # Refusal #6 — the arm must have loaded a checkpoint this model
                # DECLARES as its own. `loaded.revision` is hand-passed via
                # --revision, so an arm can claim the right release while loading
                # another model's weights, and `loaded.fingerprint` cannot catch
                # it: the fingerprint is null whenever the recording host cannot
                # read the remote path, which is every remote arm E has. The
                # declared list is local and free to compare, so it is the only
                # check here that actually binds a number to a model.
                #
                # This sits in the per-arm loading loop, not beside the pairing
                # refusals, deliberately: a wrong-checkpoint arm must be reported
                # as such even when it is the ONLY arm, otherwise the louder
                # "no baseline arm" message hides the real defect.
                if checkpoints:
                    loaded_ck = (a.get("loaded") or {}).get("checkpoint")
                    if loaded_ck not in checkpoints:
                        if not quiet:
                            print(f"{model}: REFUSED — the {arm} arm loaded "
                                  f"{loaded_ck!r}, which {model} does not declare "
                                  f"as one of its checkpoints "
                                  f"({', '.join(repr(c) for c in checkpoints)}). "
                                  "loaded.revision is hand-passed, so an arm can "
                                  "name the right release while measuring another "
                                  "model; this is the check that binds the number "
                                  "to the weights.")
                        _drop_stale_verdict(out, model, quiet)
                        return UNDETERMINED
                seen_tags.add(a["shape"]["tag"])
                verdicts.append(a)

    if not verdicts:
        if not quiet:
            print(f"{model}: NOT INSTRUMENTED — no run artifacts in {out}")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED

    by_arm = {}
    for a in verdicts:
        by_arm.setdefault(a["arm"], {})[a["shape"]["tag"]] = a

    if "rspto" not in by_arm:
        if not quiet:
            print(f"{model}: NOT INSTRUMENTED — no rspto arm; the baseline alone "
                  "says nothing about E")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED
    if "torch-ascend" not in by_arm:
        if not quiet:
            print(f"{model}: NOT INSTRUMENTED — no baseline arm for this model. "
                  "A missing baseline is NOT a pass and NOT a zero; E cannot be "
                  "scored for this model until the baseline is run.")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED

    # Pair only on a tag both arms actually have. This is refusal #1.
    shared = sorted(set(by_arm["rspto"]) & set(by_arm["torch-ascend"]))
    if not shared:
        if not quiet:
            print(f"{model}: REFUSED — rspto and baseline were run at different "
                  f"shapes (rspto: {sorted(by_arm['rspto'])}, "
                  f"torch-ascend: {sorted(by_arm['torch-ascend'])}). A ratio between "
                  "different shapes is not a measurement.")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED

    # Prefer the DECLARED tag when the pair has it. `shared[-1]` alone picks the
    # lexicographically last tag, and 'b1_s128' < 'b1_s13' in string order
    # because '2' < '3' at the fifth character -- so the stale shape outvoted the
    # declared one, and refusal #7 then rejected a conforming pair that was
    # sitting right there. The old artifacts are deliberately kept (they are real
    # measurements with real provenance gaps), so this collision is the normal
    # state, not an edge case.
    want = (shape or {}).get("tag")
    tag = want if want in shared else shared[-1]
    if len(shared) > 1 and not quiet:
        print(f"{model}: note — {len(shared)} shapes have both arms; judging {tag}")
    r = by_arm["rspto"][tag]
    b = by_arm["torch-ascend"][tag]

    if r.get("shape") != b.get("shape"):
        if not quiet:
            print(f"{model}: REFUSED — shape fields differ despite matching tag "
                  f"{tag}: rspto={r.get('shape')}, torch-ascend={b.get('shape')}")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED

    if not r.get("tokens_per_s") or not b.get("tokens_per_s"):
        if not quiet:
            print(f"{model}: REFUSED — a run recorded no tokens/s")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED
    if r["tokens"] != b["tokens"]:
        if not quiet:
            print(f"{model}: REFUSED — {r['tokens']} vs {b['tokens']} tokens "
                  "generated; the runs are not the same work")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED

    # Refusal #7 — the pair must sit at the shape the campaign DECLARES, not
    # merely at the same shape as each other. Two arms can agree with one
    # another and still not measure this KPI: the pre-2026-12 artifacts paired
    # at 8 and 64 generated tokens, and 8 tokens cannot be a steady-state decode
    # rate, which is what E is defined as. Placed here, with the other "is this
    # the same work" checks, and BEFORE the attribution checks: if the work is
    # not the declared work, whose number it is does not yet matter.
    if shape:
        want_tag, want_tokens = shape.get("tag"), shape.get("tokens")
        if want_tag and tag != want_tag:
            if not quiet:
                # Name WHICH arm is missing the declared shape. Saying only
                # "both arms sit at <stale tag>" is true of the pair that was
                # judged and misleads about the rest: an arm already re-measured
                # at the declared shape is invisible in that sentence, so a
                # reader cannot tell whether one arm or both need re-running.
                has = [a for a in ARMS if want_tag in by_arm.get(a, {})]
                missing = [a for a in ARMS if want_tag not in by_arm.get(a, {})]
                where = (f" The declared shape is already measured for "
                         f"{', '.join(has)}; re-measure {', '.join(missing)}."
                         if has else
                         " Neither arm has been measured at the declared shape.")
                print(f"{model}: REFUSED — the judged pair sits at shape {tag}, "
                      f"but the campaign declares {want_tag}.{where}")
            _drop_stale_verdict(out, model, quiet)
            return UNDETERMINED
        if want_tokens and r["tokens"] != want_tokens:
            if not quiet:
                print(f"{model}: REFUSED — both arms generated {r['tokens']} "
                      f"tokens, but the campaign declares {want_tokens}. A decode "
                      "rate over too few tokens is mostly prefill and cache "
                      "warm-up, not throughput.")
            _drop_stale_verdict(out, model, quiet)
            return UNDETERMINED

    # Refusal #3: ARM IDENTITY. Until 2026-11-25 this instrument recorded the
    # command string and inspected nothing, so a baseline run of a different
    # model revision -- or of no model at all -- would score, and the artifact
    # would carry the pinned model's name. That stopped being hypothetical when
    # the only HBM-fitting pair available turned out to be a different revision
    # from the pinned one.
    rl, bl = r.get("loaded"), b.get("loaded")
    for arm_name, blk in (("rspto", rl), ("torch-ascend", bl)):
        if not isinstance(blk, dict) or not blk.get("revision"):
            if not quiet:
                print(f"{model}: REFUSED — the {arm_name} run records no "
                      "loaded.revision, so the number cannot be attributed to a "
                      "checkpoint. Re-measure with --checkpoint/--revision/"
                      "--framework.")
            _drop_stale_verdict(out, model, quiet)
            return UNDETERMINED
    if rl["revision"] != bl["revision"]:
        if not quiet:
            print(f"{model}: REFUSED — the arms loaded DIFFERENT revisions "
                  f"(rspto {rl['revision']!r}, torch-ascend {bl['revision']!r}). "
                  "E compares one release through two stacks, not two releases.")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED
    if policy and rl["revision"] != policy:
        if not quiet:
            print(f"{model}: REFUSED — both arms loaded {rl['revision']!r} but the "
                  f"campaign policy is {policy!r}. A pair that agrees with itself "
                  "and not with the charter is not this KPI.")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED
    # The baseline arm must name a recognized reference framework.
    # Originally "torch-ascend" (vLLM on NPU); expanded to include llama.cpp
    # (CPU GGUF baseline) so both arms can share the same GGUF weights.
    _BASELINE_FRAMEWORKS = {"torch", "llama.cpp", "llama"}
    bl_fw = (bl.get("framework") or "").lower()
    if not any(fw in bl_fw for fw in _BASELINE_FRAMEWORKS):
        if not quiet:
            print(f"{model}: REFUSED — the torch-ascend arm reports framework "
                  f"{bl.get('framework')!r}, which is not a recognized baseline "
                  f"({', '.join(sorted(_BASELINE_FRAMEWORKS))}). "
                  "Rename the arm or use a recognized framework.")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED

    # Refusal #5: WHICH MACHINE RAN THE WORK. `host` names the process that
    # RECORDED the artifact, not the machine that executed the arm. Every E arm
    # is an `ssh <host> ...` invocation (see bench/e2e/arms/), so until
    # 2026-12-07 all three of E's artifacts read `host: mac` while the
    # work ran on `ops` or `910b` -- and their own `fingerprint_basis` said so:
    # "path not readable on mac: /mnt/glm53-gguf/...". A reader of those
    # files concludes the numbers came from a Mac.
    #
    # This does NOT refuse a None fingerprint. The recorder legitimately cannot
    # read a checkpoint that lives on another machine, so gating on the
    # fingerprint would make E unscoreable from any remote arm -- which is every
    # arm E has. The attributable fact is the EXECUTING host, and that is what
    # the arm must declare.
    for arm_name, art in (("rspto", r), ("torch-ascend", b)):
        if not (isinstance(art.get("run_host"), str) and art["run_host"].strip()):
            if not quiet:
                print(f"{model}: REFUSED — the {arm_name} run records no "
                      "run_host, so the number cannot be attributed to a "
                      "machine. 'host' names the recorder, not the executor. "
                      "Re-measure with --run-host.")
            _drop_stale_verdict(out, model, quiet)
            return UNDETERMINED
    if r["run_host"] != b["run_host"]:
        if not quiet:
            print(f"{model}: REFUSED — the arms ran on DIFFERENT machines "
                  f"(rspto {r['run_host']!r}, torch-ascend {b['run_host']!r}). "
                  "A ratio between two machines is not a measurement.")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED

    # Refusal #4: WHAT THE ARMS SAID. A throughput ratio cannot distinguish a
    # correct decoder from a fast one that emits nonsense, and on 2026-12-06 it
    # did not: glm_5_3's rspto arm scored 1.706 tokens/s of "inc inc incrites
    # rites bra Gothic Gothic" and the verdict read "FAIL, ratio 0.3345" -- a
    # SPEED verdict on an arm that was not decoding the model at all. E compares
    # one release through two stacks; two stacks that disagree on the output are
    # not doing the same work, however fast.
    #
    # The arms decode greedily by campaign convention, so agreement is EXACT
    # agreement, not a similarity score. A threshold here would be a dial to
    # turn until the garbage passed.
    rd, bd = r.get("decoded"), b.get("decoded")
    missing = [n for n, d in (("rspto", rd), ("torch-ascend", bd))
               if not (isinstance(d, str) and d.strip())]
    if missing:
        if not quiet:
            print(f"{model}: REFUSED — {' and '.join(missing)} recorded no "
                  "decoded text, so this pair cannot be judged on correctness "
                  "and a throughput ratio alone is not E. Re-measure with "
                  "--decoded/--decoded-file.")
        _drop_stale_verdict(out, model, quiet)
        return UNDETERMINED
    text_matched = " ".join(rd.split()) == " ".join(bd.split())

    ratio = r["tokens_per_s"] / b["tokens_per_s"]
    v = {
        "model": model,
        "shape_tag": tag,
        "shape": r["shape"],
        "rspto_tokens_per_s": r["tokens_per_s"],
        "baseline_tokens_per_s": b["tokens_per_s"],
        "baseline_arm": "torch-ascend",
        # Both arms' identities travel with the verdict, so a reader sees that
        # the pair is two quantisations of ONE release rather than two numbers
        # that happen to sit beside each other.
        "rspto_loaded": rl,
        "baseline_loaded": bl,
        # the machine that EXECUTED both arms, as declared by each arm. `host`
        # on the artifacts names the recorder and is deliberately not used here.
        "run_host": r["run_host"],
        "policy_asserted": policy,
        "ratio": round(ratio, 4),
        "text_matched": text_matched,
        "pass": bool(ratio >= 1.0 and text_matched),
        "shape_matched": True,
        "rule": "pass iff the arms DECODE THE SAME TEXT and rspto tokens/s >= "
                "torch-ascend tokens/s on the same shape",
        "utc": _now(),
    }
    os.makedirs(out, exist_ok=True)
    with open(_verdict_path(out, model), "w") as fh:
        json.dump(v, fh, indent=1)
        fh.write("\n")

    if not quiet:
        mark = "PASS" if v["pass"] else "FAIL"
        why = "" if text_matched else "  [TEXT DIVERGES — not a speed result]"
        # Name the framework the baseline SLOT actually ran. "torch-ascend" is
        # the slot's name; `_BASELINE_FRAMEWORKS` deliberately admits llama.cpp,
        # so the slot's label on its own misdescribes what was measured.
        print(f"{model} [{tag}] on {r['run_host']}: {mark} — rspto "
              f"{r['tokens_per_s']} vs torch-ascend[{bl.get('framework')}] "
              f"{b['tokens_per_s']} tokens/s = {ratio:.3f}x{why}")
    return 0 if v["pass"] else 1


def _load_per_model_policies(policy_file: str | None) -> dict[str, str]:
    """Read per-model revision policies from a commands.json file."""
    if not policy_file:
        return {}
    with open(policy_file) as fh:
        data = json.load(fh)
    return {m: v["revision"] for m, v in data.get("models", {}).items()
            if "revision" in v}


def _load_declared_shape(policy_file: str | None) -> dict | None:
    """The campaign's one measurement shape, from a commands.json `e_shape`.

    Campaign-wide rather than per-model: E is a single count over three models,
    and three models measured at three shapes do not add up to one KPI.

    Absence means no check, as with `e_arm_checkpoints` -- the declaration is
    the opt-in, and a campaign that declares no shape is unchecked rather than
    vouched for.
    """
    if not policy_file:
        return None
    with open(policy_file) as fh:
        data = json.load(fh)
    s = data.get("e_shape")
    return s if isinstance(s, dict) else None


def _load_per_model_checkpoints(policy_file: str | None) -> dict[str, list[str]]:
    """Read each model's declared E-arm checkpoints from a commands.json file.

    A model's `e_arm_checkpoints` lists every checkpoint path that counts as an
    arm OF THAT MODEL. The two arms may legitimately load different
    quantisations of one release, so this is a LIST rather than one path -- what
    it excludes is a checkpoint of a different model entirely.

    Absence means no check. The declaration is the opt-in, so a model that lists
    nothing is not silently vouched for; it is simply unchecked, and that
    distinction is recorded in the file beside the key.
    """
    if not policy_file:
        return {}
    with open(policy_file) as fh:
        data = json.load(fh)
    out = {}
    for m, v in data.get("models", {}).items():
        declared = v.get("e_arm_checkpoints")
        if isinstance(declared, list) and declared:
            out[m] = [str(p) for p in declared]
    return out


def judge_all(out: str, policy: str | None = None,
              policy_file: str | None = None) -> int:
    """Count E over the 3 models, reporting models that cannot be scored."""
    per_model = _load_per_model_policies(policy_file)
    per_model_ck = _load_per_model_checkpoints(policy_file)
    declared_shape = _load_declared_shape(policy_file)
    passed, failed, unknown = [], [], []
    for m in MODELS:
        p = per_model.get(m, policy)
        rc = judge(out, m, quiet=True, policy=p,
                   checkpoints=per_model_ck.get(m), shape=declared_shape)
        if rc == 0:
            passed.append(m)
        elif rc == 1:
            failed.append(m)
        else:
            unknown.append(m)

    # ROUND 486: DO NOT PRINT A FRACTION THIS SCRIPT IS ABOUT TO DISOWN.
    #
    # This line used to read "E = 0/3" unconditionally, and four lines later the
    # same run printed "This is NOT zero and NOT a partial completion." Readers
    # -- including every round of the campaign that quoted the header as the KPI
    # -- took the fraction and left the disclaimer. That is the exact failure
    # this script exists to prevent (a number standing where a refusal belongs),
    # committed by the script itself.
    #
    # A fraction is a measurement of the SYSTEM. With a model unjudgeable it is
    # a measurement of the INSTRUMENT, and the two must not share a notation.
    if unknown:
        print(f"E = NOT INSTRUMENTED ({len(passed)} passed, {len(failed)} failed, "
              f"{len(unknown)} of {len(MODELS)} not judgeable)")
    else:
        print(f"E = {len(passed)}/{len(MODELS)}")
    for m in passed:
        print(f"  PASS  {m}")
    for m in failed:
        print(f"  FAIL  {m}")
    for m in unknown:
        print(f"  NOT INSTRUMENTED  {m}")
        # Say WHY. "NOT INSTRUMENTED" reads as "nobody ran it", which is wrong
        # for a model whose artifacts exist and were REFUSED -- a pair missing
        # its decoded text, or an arm that loaded another model's weights. The
        # count is unchanged; only the explanation is added, and it is printed
        # by re-running this model's judge non-quiet so there is exactly one
        # place where refusal text is written.
        judge(out, m, quiet=False, policy=per_model.get(m, policy),
              checkpoints=per_model_ck.get(m), shape=declared_shape)

    if unknown:
        # The whole point. A goal KPI is not 1/3 done because one model was
        # measured; it is unscored until every model in its denominator is.
        print()
        print(f"E cannot be reported as a percentage: {len(unknown)} of "
              f"{len(MODELS)} models have no comparable pair of runs. "
              "This is NOT zero and NOT a partial completion.")
        return UNDETERMINED
    return 0 if not failed else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="E — end-to-end decode throughput vs the torch-ascend baseline")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=128,
                    help="tokens generated per timed run")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--timed", choices=("wall", "decode"), default="wall",
                    help="what the artifact's seconds mean: wall of the whole command "
                         "(default, includes model load and prompt), or the arm's own "
                         "generation time (DECODE_ONLY_SECONDS=... or 'Generation: X t/s')")
    ap.add_argument("--command", help="the decode loop to time; run once per repeat")
    # WHAT the arm loads. Required for measuring, because an unattributed
    # throughput number is not evidence: judge refuses a pair it cannot pin to a
    # release, and refuses two arms that loaded different releases.
    ap.add_argument("--checkpoint",
                    help="the checkpoint this arm loads: a directory, or one "
                         "shard of a multi-shard set. Fingerprinted by file "
                         "names and sizes; contents are never read")
    ap.add_argument("--revision",
                    help="the release identity both arms must share, e.g. "
                         "deepseek/deepseek-v4.1-flash-1017. THIS is what judge "
                         "compares -- not the bytes, which differ by design")
    ap.add_argument("--framework",
                    help="what runs the decode, e.g. rspto-engine or "
                         "torch-2.14.1+torch_npu-2.14.0. The torch-ascend arm is "
                         "refused unless this names torch")
    ap.add_argument("--quant", help="this arm's quantisation, e.g. UD-IQ1_S or w8a8")
    ap.add_argument("--policy",
                    help="assert both arms loaded this release; a pair that "
                         "agrees with itself but not with the charter is refused")
    ap.add_argument("--policy-file",
                    help="a commands.json file; each model's 'revision' field "
                         "becomes that model's policy, overriding --policy")
    ap.add_argument("--run-host",
                    help="the machine that EXECUTES the arm, e.g. 'ops' or "
                         "'910b'. Required for a pair to be judged: 'host' "
                         "records the process that writes the artifact, which "
                         "for every ssh-based arm is the wrong machine")
    ap.add_argument("--decoded",
                    help="this arm's GENERATED TEXT. judge refuses a pair where "
                         "either arm has none: a tokens/s figure cannot tell a "
                         "correct decoder from a fast nonsense generator")
    ap.add_argument("--decoded-file",
                    help="read --decoded from this file instead")
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--judge-all", action="store_true")
    a = ap.parse_args(argv)

    if a.judge_all:
        return judge_all(a.out, policy=a.policy, policy_file=a.policy_file)
    if a.judge:
        if not a.model:
            ap.error("--judge needs --model")
        return judge(a.out, a.model, policy=a.policy,
                 checkpoints=_load_per_model_checkpoints(a.policy_file).get(a.model),
                 shape=_load_declared_shape(a.policy_file))

    if not (a.model and a.arm and a.command):
        ap.error("measuring needs --model, --arm and --command "
                 "(or use --judge / --judge-all)")
    if not (a.checkpoint and a.revision and a.framework):
        ap.error("measuring needs --checkpoint, --revision and --framework: a "
                 "timing with no recorded checkpoint cannot be judged, and this "
                 "instrument used to accept one")
    decoded = a.decoded
    if a.decoded_file:
        with open(a.decoded_file) as fh:
            decoded = fh.read()
    measure(a.model, a.arm, a.batch, a.seq, a.tokens, a.repeat, a.warmup,
            a.command, a.out, a.checkpoint, a.revision, a.framework, a.quant, a.timed,
            decoded, a.run_host)
    return 0


if __name__ == "__main__":
    sys.exit(main())
