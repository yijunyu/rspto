"""E must refuse a pair it cannot attribute to one release.

WHY THIS EXISTS. Until 2026-11-25 ``run_e2e.py`` declared its arms as ``rspto``
and ``torch-ascend`` and then timed whatever ``--command`` it was handed, storing
the command string and inspecting nothing. It refused the two things it could see
-- unequal shape tags, and a missing arm -- but never what each arm LOADED. That
stopped being hypothetical when the only HBM-fitting checkpoint pair available on
the campaign's hosts turned out to be a different model revision from the pinned
one: a baseline run of the wrong release would have scored, and the artifact would
have carried the pinned model's name.

The four cases below are the whole claim: one legitimate pair judges, and each of
the three ways a pair can be unattributable refuses with exit 2.
"""

import importlib.util
import json
import os
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
E2E = REPO / "bench" / "e2e" / "run_e2e.py"


def _harness():
    """Load run_e2e.py by path; bench/e2e is not a package."""
    spec = importlib.util.spec_from_file_location("run_e2e_under_test", E2E)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _artifact(tmp, arm, revision, framework, tokens_per_s, decoded="the capital of France is Paris",
              run_host="ops", checkpoint=None, tag="b1_s128", seq=128, tokens=128):
    """One arm's artifact, in the shape measure() writes."""
    art = {
        "model": "deepseek_v41",
        "arm": arm,
        "shape": {"batch": 1, "seq": seq, "tag": tag},
        "tokens": tokens,
        "seconds": 1.0,
        "tokens_per_s": tokens_per_s,
        "repeat": 1,
        "warmup": 0,
        "all_seconds": [1.0],
        "device": "test",
        "cann": "test",
        "host": "test",
        # ROUND 468: the machine that EXECUTED the arm. "host" above is the
        # RECORDER, which for every ssh-based arm is a different machine.
        "run_host": run_host,
        "command": "true",
        "log": "",
        # ROUND 457: Refusal #4 needs the arm's GENERATED TEXT. The default is
        # the SAME string for both arms, because these four cases are about
        # ATTRIBUTION -- which release an arm loaded -- and must not also be
        # exercising the correctness gate. The gate has its own cases below.
        "decoded": decoded,
        "utc": "2026-11-25T00:00:00Z",
    }
    if revision is not None:
        art["loaded"] = {
            # ROUND 472: refusal #6 compares this against the model's declared
            # e_arm_checkpoints. Default stays per-arm and undeclared, so the
            # attribution cases above are unaffected by the new check.
            "checkpoint": checkpoint if checkpoint is not None else f"/nowhere/{arm}",
            "revision": revision,
            "framework": framework,
            "quant": None,
            "fingerprint": None,
            "fingerprint_basis": "path not readable in this test",
        }
    p = os.path.join(tmp, f"deepseek_v41.{arm}.{tag}.json")
    with open(p, "w") as fh:
        json.dump(art, fh)
    return art


PINNED = "deepseek/deepseek-v4.1-flash-1017"


def test_a_matching_pair_is_judged(tmp_path):
    """The control. Two arms, one release, a torch baseline -> a verdict, not a refusal."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0)
    _artifact(out, "torch-ascend", PINNED, "torch-2.14.1+torch_npu-2.14.0", 1.0)
    rc = h.judge(out, "deepseek_v41", quiet=True, policy=PINNED)
    assert rc == 0, "a matching pair with rspto ahead of the baseline must PASS"
    v = json.load(open(os.path.join(out, "deepseek_v41.verdict.json")))
    assert v["ratio"] == 2.0
    # Both identities must travel with the verdict, or a reader cannot audit it.
    assert v["rspto_loaded"]["revision"] == PINNED
    assert v["baseline_loaded"]["revision"] == PINNED
    assert v["policy_asserted"] == PINNED


def test_two_arms_on_different_revisions_are_refused(tmp_path):
    """The round-254 trap: the only pair that fits is a DIFFERENT release."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0)
    _artifact(out, "torch-ascend", "deepseek/deepseek-v4-flash-0731",
              "torch-2.14.1+torch_npu-2.14.0", 1.0)
    rc = h.judge(out, "deepseek_v41", quiet=True)
    assert rc == h.UNDETERMINED, (
        "two releases compared through two stacks is not this KPI, and a ratio "
        "across them would have scored before 2026-11-25")
    assert not os.path.exists(os.path.join(out, "deepseek_v41.verdict.json")), (
        "a refusal must not leave a verdict file behind")


def test_an_arm_with_no_recorded_checkpoint_is_refused(tmp_path):
    """An unattributed timing is not evidence, however fast it is."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0)
    _artifact(out, "torch-ascend", None, None, 1.0)   # no `loaded` block at all
    assert h.judge(out, "deepseek_v41", quiet=True) == h.UNDETERMINED


def test_a_baseline_that_is_not_recognized_is_refused(tmp_path):
    """The baseline arm must name a recognized reference framework."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0)
    _artifact(out, "torch-ascend", PINNED, "my-custom-engine", 1.0)
    assert h.judge(out, "deepseek_v41", quiet=True) == h.UNDETERMINED, (
        "an unrecognized framework should be refused as baseline")


def test_llama_cpp_is_accepted_as_baseline(tmp_path):
    """llama.cpp is a recognized baseline framework alongside torch."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0)
    _artifact(out, "torch-ascend", PINNED, "llama.cpp", 1.0)
    assert h.judge(out, "deepseek_v41", quiet=True) == 0, (
        "llama.cpp should be accepted as a recognized baseline")


def test_a_pair_that_disagrees_with_the_policy_is_refused(tmp_path):
    """Both arms agreeing with each other is not the same as agreeing with the charter."""
    h = _harness()
    out = str(tmp_path)
    other = "deepseek/deepseek-v4-flash-0731"
    _artifact(out, "rspto", other, "rspto-engine", 2.0)
    _artifact(out, "torch-ascend", other, "torch-2.14.1+torch_npu-2.14.0", 1.0)
    assert h.judge(out, "deepseek_v41", quiet=True, policy=PINNED) == h.UNDETERMINED
    # ... and with no policy asserted the same pair is a legitimate measurement.
    assert h.judge(out, "deepseek_v41", quiet=True) == 0


def test_the_fingerprint_counts_the_shards_it_can_see(tmp_path):
    """A directory holding 1 of 46 shards must not fingerprint like the full set.

    This is the accident that read, for four rounds, as "the baseline arm does not
    exist": a stub directory with one shard and no index.
    """
    h = _harness()
    full = tmp_path / "full"
    stub = tmp_path / "stub"
    full.mkdir()
    stub.mkdir()
    for i in range(1, 4):
        (full / f"w-0000{i}-of-00003.safetensors").write_bytes(b"x" * (100 + i))
    (stub / "w-00001-of-00003.safetensors").write_bytes(b"x" * 101)
    fp_full, basis_full = h._checkpoint_fingerprint(str(full))
    fp_stub, _ = h._checkpoint_fingerprint(str(stub))
    assert fp_full and fp_stub and fp_full != fp_stub
    assert "3 file(s)" in basis_full
    # Naming ONE shard must fingerprint the whole set beside it, because that is
    # how a multi-shard GGUF is named on a command line.
    fp_by_shard, _ = h._checkpoint_fingerprint(str(full / "w-00001-of-00003.safetensors"))
    assert fp_by_shard == fp_full
    # An unreadable path degrades to a recorded absence, never to a verdict: the
    # judging host is often not the measuring host.
    fp_missing, basis_missing = h._checkpoint_fingerprint(str(tmp_path / "nope"))
    assert fp_missing is None and "not readable" in basis_missing


# ---------------------------------------------------------------------------
# ROUND 457: THE CORRECTNESS GATE.
#
# Until this round E's rule was "pass iff rspto tokens/s >= torch-ascend
# tokens/s on the same shape" -- no correctness term at all. The rspto arms on
# record were emitting nonsense (glm_5_3's log: "inc inc incrites rites bra
# Gothic Gothic") and still scored a throughput figure, and glm_5_3's verdict
# read FAIL with ratio 0.3345: a SPEED verdict on an arm that was not decoding
# the model. The KPI was satisfiable by a fast nonsense generator.
#
# These three cases are the whole claim: no text refuses, diverging text fails
# even when FASTER than the baseline, and matching text with enough speed passes.


def test_a_pair_with_no_decoded_text_is_refused(tmp_path):
    """No decoded text is UNDETERMINED, not a fail.

    The distinction matters: a fail says "we measured it and it lost", which is
    what the stale glm_5_3 verdict said about an arm nobody had checked.
    """
    mod = _harness()
    _artifact(str(tmp_path), "rspto", PINNED, "rspto-engine", 10.0, decoded=None)
    _artifact(str(tmp_path), "torch-ascend", PINNED, "llama.cpp", 5.0, decoded=None)
    assert mod.judge(str(tmp_path), "deepseek_v41", quiet=True) == mod.UNDETERMINED


def test_a_faster_arm_that_decodes_different_text_does_not_pass(tmp_path):
    """TWICE the baseline's throughput and it still must not pass.

    This is the case that was live: speed cannot buy a verdict. The ratio here
    is 2.0, so a rule without a correctness term would read PASS.
    """
    mod = _harness()
    _artifact(str(tmp_path), "rspto", PINNED, "rspto-engine", 10.0,
              decoded="inc inc incrites rites bra Gothic Gothic")
    _artifact(str(tmp_path), "torch-ascend", PINNED, "llama.cpp", 5.0,
              decoded="the capital of France is Paris")
    assert mod.judge(str(tmp_path), "deepseek_v41", quiet=True) == 1
    v = json.loads((tmp_path / "deepseek_v41.verdict.json").read_text())
    assert v["ratio"] == 2.0, "the fixture must be FASTER, or the case proves nothing"
    assert v["text_matched"] is False
    assert v["pass"] is False


def test_a_refusal_removes_a_stale_verdict(tmp_path):
    """A refusal that leaves a verdict on disk is not a refusal.

    glm_5_3.verdict.json sat on disk asserting the old speed-only rule while the
    current rule would refuse to form it. The next reader finds a verdict and
    believes it.
    """
    mod = _harness()
    _artifact(str(tmp_path), "rspto", PINNED, "rspto-engine", 10.0)
    _artifact(str(tmp_path), "torch-ascend", PINNED, "llama.cpp", 5.0)
    assert mod.judge(str(tmp_path), "deepseek_v41", quiet=True) == 0
    stale = tmp_path / "deepseek_v41.verdict.json"
    assert stale.exists()
    # Now break attribution: the pair becomes unjudgeable and the verdict must go.
    _artifact(str(tmp_path), "torch-ascend", PINNED, "llama.cpp", 5.0, decoded=None)
    assert mod.judge(str(tmp_path), "deepseek_v41", quiet=True) == mod.UNDETERMINED
    assert not stale.exists(), "the refusal left a verdict formed under an earlier rule"



def test_an_arm_that_loaded_another_models_weights_is_refused(tmp_path):
    """The round-472 defect. deepseek_v41's only artifact loaded the V4 MXFP4
    file while declaring the V4.1 revision, so it AGREED with the charter:
    loaded.revision is hand-passed, and loaded.fingerprint was null because the
    recording host could not read the remote path -- which is true of every
    remote arm E has. The declared-checkpoint list is the only thing that binds
    the number to the weights."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0,
              checkpoint="/data0/ds4mx/DeepSeek-V4-Flash-MXFP4-merged.gguf")
    _artifact(out, "torch-ascend", PINNED, "llama.cpp", 1.0,
              checkpoint="/data0/ds4v41/V4.1-UD-IQ1_S-00001-of-00005.gguf")
    rc = h.judge(out, "deepseek_v41", quiet=True, policy=PINNED,
                 checkpoints=["/data0/ds4v41/V4.1-UD-IQ1_S-00001-of-00005.gguf"])
    assert rc == h.UNDETERMINED, (
        "an arm loading an undeclared checkpoint must be refused even though its "
        "hand-passed revision matches the policy")


def test_the_same_file_under_two_host_mounts_is_accepted(tmp_path):
    """glm_5_3's arms recorded /mnt/... because they ran on ops, while 910b
    mounts the same file at /data0/.... Refusing one spelling of one file would
    reject a legitimate pair, which is why the declaration is a LIST."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0, checkpoint="/mnt/g/x.gguf")
    _artifact(out, "torch-ascend", PINNED, "llama.cpp", 1.0, checkpoint="/data0/g/x.gguf")
    rc = h.judge(out, "deepseek_v41", quiet=True, policy=PINNED,
                 checkpoints=["/mnt/g/x.gguf", "/data0/g/x.gguf"])
    assert rc == 0, "both mounts are declared, so neither arm may be refused on checkpoint"


def test_an_undeclared_checkpoint_list_means_no_check(tmp_path):
    """Absence is the opt-out, as with the device declaration: a model that
    declares nothing is UNCHECKED, not vouched for. With no list, a pair that is
    otherwise sound must still be judged."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0, checkpoint="/anything/at/all.gguf")
    _artifact(out, "torch-ascend", PINNED, "llama.cpp", 1.0, checkpoint="/somewhere/else.gguf")
    assert h._load_per_model_checkpoints(None) == {}
    rc = h.judge(out, "deepseek_v41", quiet=True, policy=PINNED, checkpoints=None)
    assert rc == 0, "with no declaration there is no checkpoint check"


def test_the_declaration_is_read_from_the_policy_file(tmp_path):
    """refusal #6's list comes from commands.json, so the loader must find it
    and must ignore a model that declares an empty list."""
    h = _harness()
    pf = tmp_path / "commands.json"
    pf.write_text(json.dumps({"models": {
        "deepseek_v41": {"e_arm_checkpoints": ["/a.gguf", "/b.gguf"]},
        "glm_5_3": {"e_arm_checkpoints": []},
        "kimi_k3": {},
    }}))
    got = h._load_per_model_checkpoints(str(pf))
    assert got == {"deepseek_v41": ["/a.gguf", "/b.gguf"]}


def test_a_pair_that_agrees_with_itself_but_not_the_charter_is_refused(tmp_path):
    """Round 473. Two arms can agree with each other and still not measure this
    KPI: the pre-2026-12 artifacts paired at 8 and 64 generated tokens, and a
    rate over 8 tokens is prefill and cache warm-up, not throughput."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0)
    _artifact(out, "torch-ascend", PINNED, "llama.cpp", 1.0)
    # The artifacts are b1_s128/128 tokens; declare a different shape.
    rc = h.judge(out, "deepseek_v41", quiet=True, policy=PINNED,
                 shape={"tag": "b1_s13", "tokens": 8})
    assert rc == h.UNDETERMINED, "a matching pair at an undeclared shape must be refused"


def test_the_declared_shape_accepts_a_conforming_pair(tmp_path):
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0)
    _artifact(out, "torch-ascend", PINNED, "llama.cpp", 1.0)
    rc = h.judge(out, "deepseek_v41", quiet=True, policy=PINNED,
                 shape={"tag": "b1_s128", "tokens": 128})
    assert rc == 0, "the declared shape is exactly what these artifacts carry"


def test_no_declared_shape_means_no_shape_check(tmp_path):
    """Absence is the opt-out, as with e_arm_checkpoints."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0)
    _artifact(out, "torch-ascend", PINNED, "llama.cpp", 1.0)
    assert h._load_declared_shape(None) is None
    assert h.judge(out, "deepseek_v41", quiet=True, policy=PINNED, shape=None) == 0


def test_the_declared_shape_is_read_from_the_policy_file(tmp_path):
    h = _harness()
    pf = tmp_path / "commands.json"
    pf.write_text(json.dumps({"e_shape": {"batch": 1, "seq": 128, "tokens": 128,
                                          "tag": "b1_s128"}}))
    got = h._load_declared_shape(str(pf))
    assert got["tag"] == "b1_s128" and got["tokens"] == 128
    pf.write_text(json.dumps({"e_shape": "not a dict"}))
    assert h._load_declared_shape(str(pf)) is None


def test_a_stale_shape_must_not_outvote_the_declared_one(tmp_path):
    """Round 474. judge picked `sorted(shared)[-1]`, and in STRING order
    'b1_s128' < 'b1_s13' because '2' < '3' at the fifth character -- so the
    lexicographically last tag is the STALE one. With refusal #7 in place that
    silently rejects a CONFORMING pair whenever a stale pair sits beside it,
    which is exactly the state every model is in while the old b1_s13 artifacts
    are kept (and they are kept on purpose: they are real measurements with real
    provenance gaps, and deleting evidence to make the instrument read better is
    not a fix)."""
    h = _harness()
    out = str(tmp_path)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0, tag="b1_s13", seq=13, tokens=64)
    _artifact(out, "torch-ascend", PINNED, "llama.cpp", 1.0, tag="b1_s13", seq=13, tokens=64)
    _artifact(out, "rspto", PINNED, "rspto-engine", 2.0, tag="b1_s128")
    _artifact(out, "torch-ascend", PINNED, "llama.cpp", 1.0, tag="b1_s128")
    rc = h.judge(out, "deepseek_v41", quiet=True, policy=PINNED,
                 shape={"tag": "b1_s128", "tokens": 128})
    assert rc == 0, (
        "a conforming b1_s128 pair exists; judge must judge IT rather than the "
        "lexicographically-later stale b1_s13 pair")

if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_a_pair_that_does_not_say_which_machine_ran_it_is_refused(tmp_path):
    """ROUND 468: `host` names the recorder, not the executor.

    Every E arm is an `ssh <host> ...` invocation, so until this refusal existed all
    three of E's artifacts read ``host: mac`` while the work ran on ``ops``
    or ``910b`` -- and their own ``fingerprint_basis`` said as much, "path not
    readable on mac". A reader of those files concludes the numbers came
    from a Mac.
    """
    h = _harness()
    for arm in ("rspto", "torch-ascend"):
        a = _artifact(str(tmp_path), arm, PINNED, "rspto-engine" if arm == "rspto" else "torch", 10.0)
        del a["run_host"]
        with open(os.path.join(str(tmp_path), f"deepseek_v41.{arm}.b1_s128.json"), "w") as fh:
            json.dump(a, fh)
    assert h.judge(str(tmp_path), "deepseek_v41", quiet=True) == h.UNDETERMINED


def test_a_pair_measured_on_two_different_machines_is_refused(tmp_path):
    """A ratio between two machines is not a measurement.

    Same argument as the shape refusal: the two numbers have to come from the same
    work on the same hardware, or their quotient means nothing.
    """
    h = _harness()
    _artifact(str(tmp_path), "rspto", PINNED, "rspto-engine", 10.0, run_host="910b")
    _artifact(str(tmp_path), "torch-ascend", PINNED, "torch", 10.0, run_host="ops")
    assert h.judge(str(tmp_path), "deepseek_v41", quiet=True) == h.UNDETERMINED


def test_the_verdict_names_the_machine_that_ran_the_work(tmp_path):
    """The executing host travels with the verdict, so a reader cannot mistake it."""
    h = _harness()
    _artifact(str(tmp_path), "rspto", PINNED, "rspto-engine", 12.0, run_host="910b")
    _artifact(str(tmp_path), "torch-ascend", PINNED, "torch", 10.0, run_host="910b")
    assert h.judge(str(tmp_path), "deepseek_v41", quiet=True) == 0
    v = json.load(open(os.path.join(str(tmp_path), "deepseek_v41.verdict.json")))
    assert v["run_host"] == "910b"
    # and `host` -- the recorder -- is deliberately NOT what the verdict reports
    assert v["run_host"] != "test"
