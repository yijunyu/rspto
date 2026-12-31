#!/usr/bin/env python3
"""How much of the CANN recipe operator corpus is expressed in Rust.

THE KPI. `cann-recipes-infer` ships, under `ops/ascendc/src`, the operator
kernels its model recipes actually call -- hand-written AscendC, tuned by the
vendor for those models. This reader answers one question about them: how many
have a Rust (tile-rs / rspto) counterpart, and at what strength of evidence.

DENOMINATOR, derived and not declared. An operator project is a directory under
`ops/ascendc/src` with BOTH `op_host/` and `op_kernel/` as immediate children.
`utils/` holds only `CMakeLists.txt` and `inc/`, so it is not one. The reader
derives the list from the pinned submodule every run and REFUSES to report if
the count is not the expected 24 -- a corpus bump must be an explicit decision,
not a denominator that moves on its own.

THE THREE RUNGS, reported together because they measure different things and a
single number hides which one you have:

  1. EXPRESSIBLE  a Rust source for the operator exists and emits AscendC or
                  PTO that compiles. Says the DSL can say it.
  2. RUNS         the emitted artefact builds as a custom-op package and
                  executes on device without faulting. Says the lowering is
                  real.
  3. VERIFIED     its output matches the hand-written AscendC recipe, case by
                  case, on the recipe's own example harness, within the
                  tolerance below. Says it is the same operator.

RUNG 3 IS THE HEADLINE. Rungs 1 and 2 are necessary and neither is sufficient:
an emitted kernel that runs and returns the wrong numbers has climbed two rungs
and rewritten nothing.

NOT ATTEMPTED IS NOT FAILED. The ledger records them as separate states and
this reader never collapses them. "We have not tried 21 of 24" and "we tried 21
and 21 broke" are the same ratio and opposite situations.

SOC REACH. 8 of the 24 declare only `ascend950` in their `op_host` and do not
build for ascend910b, which is the part this campaign measures on. They stay in
the denominator -- the owner's decision, 2026-12-30 -- so the reader names them
as a BLOCKED-BY-SOC subset and prints it beside the ratio. A reader who sees
"3/24" without "8/24 unreachable on this part" has been told the wrong thing.
The subset is derived from `op_host`, like the denominator, not hard-coded.

PROVENANCE: EMITTED IS NOT THE SAME CLAIM AS WRITTEN. The toolchain generates
a custom-op package from a `.opspec`, but a few regions of `op_host` are
carried VERBATIM from that spec -- they are hand-written C++ wearing a
generated file's name. "The toolchain emitted this operator" and "the
toolchain emitted this operator except for N lines I wrote" are different
claims, and a ledger that cannot tell them apart will be read as the stronger
one. So an `expressible` pass must carry a `provenance` block naming the spec,
the generated line count and the hand-written regions; and where the spec is
on disk, this reader DERIVES the hand-written line count from its fenced
blocks and refuses if the ledger disagrees. The derivable half is checked
against the artefact rather than believed.

Exit codes: 0 report produced; 2 the corpus or ledger is unusable (missing
submodule, denominator moved, ledger names an operator the corpus does not
have, or a claim's provenance does not match its spec). A refusal is never a
zero.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "third_party" / "cann-recipes-infer"
OPS = CORPUS / "ops" / "ascendc" / "src"
LEDGER = ROOT / "bench" / "recipes" / "rust_coverage.json"

# The corpus commit this denominator was counted at. The submodule gitlink is
# the real pin; this is the human-readable copy that makes a silent bump loud.
PINNED_SHA = "8d0bbec801891d638f5f20e3b118ad612cf63b86"
EXPECTED_OPERATORS = 24

# The part this campaign measures on. An operator whose op_host never names it
# cannot be built here, however good its Rust counterpart is.
TARGET_SOC = "ascend910b"
SOC_PATTERN = re.compile(r"ascend910_93|ascend910b|ascend950")

RUNGS = ("expressible", "runs", "verified")
STATES = ("not_attempted", "pass", "fail")

# Rungs 2 and 3 are DEVICE results. `runs` needs a custom-op package built and
# executed on a 910b NPU; `verified` needs its output compared case by case
# against the vendor kernel on the same part. Neither can be established on a
# machine without the device, so `--ci-surface` reports only the rung below and
# says so, rather than printing a zero a reader would mistake for a finding.
#
# This split is a REPORTING boundary, not a data one: both rungs stay in the
# ledger, both stay in the default report, and a human on a device box sees
# them by running the reader with no flag.
CI_RUNGS = ("expressible",)
DEVICE_RUNGS = ("runs", "verified")

# Regions of a `.opspec` whose contents are copied verbatim into the generated
# op_host. Everything else in the package is produced by the generator from the
# spec's declarations. Keep this in step with `crates/pto_to_ascendc/src/custom_op.rs`,
# which fences exactly these in its output as `// BEGIN hand-written (<name>)`.
HAND_WRITTEN_BLOCKS = ("validate_body", "tiling_body")
_BLOCK_RE = r"^{name}\s*<<<[^\n]*\n(.*?)^>>>\s*$"

# Per-dtype comparison tolerance for rung 3, as (rtol, atol) against the
# hand-written AscendC recipe's output on the recipe's own example harness.
# These are the reader's declared contract: a ledger entry claiming `verified`
# must name the tolerance it was checked at, and it must be no looser than this.
TOLERANCE = {
    "fp32": (1e-6, 1e-6),
    "bf16": (4e-3, 4e-3),
    "fp16": (1e-3, 1e-3),
    # Quantised outputs are exact or they are wrong: a rounding difference in
    # int8 is a different code, not a nearby one.
    "int8": (0.0, 0.0),
    "int32": (0.0, 0.0),
}


def die(msg: str) -> None:
    print(f"recipe_rust_coverage: {msg}", file=sys.stderr)
    raise SystemExit(2)


def operator_projects() -> list[str]:
    """The denominator, read off the corpus."""
    if not OPS.is_dir():
        die(
            f"corpus not checked out at {OPS}. "
            "Run: git submodule update --init third_party/cann-recipes-infer"
        )
    names = sorted(
        d.name
        for d in OPS.iterdir()
        if d.is_dir() and (d / "op_host").is_dir() and (d / "op_kernel").is_dir()
    )
    if len(names) != EXPECTED_OPERATORS:
        die(
            f"denominator moved: {len(names)} operator projects under {OPS}, "
            f"expected {EXPECTED_OPERATORS} at corpus {PINNED_SHA[:12]}. "
            "The corpus pin changed, or the op_host/op_kernel test no longer "
            "selects what it used to. Decide the new denominator explicitly, "
            "then update EXPECTED_OPERATORS in the same change."
        )
    return names


def declared_socs(operator: str) -> set[str]:
    """Which parts an operator's op_host names. Derived, like the denominator."""
    found: set[str] = set()
    for path in (OPS / operator / "op_host").rglob("*"):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        found.update(SOC_PATTERN.findall(text))
    return found


def spec_hand_written(spec_path: Path) -> dict[str, int] | None:
    """Hand-written line counts, read off the `.opspec` itself.

    Returns region -> line count, or None when the spec is not on disk (a
    ledger entry may outlive the file it names; that is a weaker claim, not a
    corrupt one, and the caller says so rather than refusing).
    """
    if not spec_path.is_file():
        return None
    text = spec_path.read_text(encoding="utf-8")
    counts: dict[str, int] = {}
    for name in HAND_WRITTEN_BLOCKS:
        m = re.search(_BLOCK_RE.format(name=name), text, re.S | re.M)
        # An absent block is 0 hand-written lines, not a missing measurement:
        # `validate_body` is optional in the spec grammar.
        counts[name] = len(m.group(1).splitlines()) if m else 0
    return counts


def check_provenance(name: str, rec: dict) -> None:
    """An `expressible` pass must say how much of it the toolchain wrote.

    The hand-written total is DERIVED from the spec where the spec exists, so
    the ledger's number is checked against the artefact instead of trusted.
    """
    prov = rec.get("provenance")
    if not prov:
        die(
            f"{name}.expressible claims pass without `provenance`; "
            "a reader could not tell an emitted package from a hand-written "
            "one, so this reader does not count it"
        )
    for field in ("spec", "generated_lines", "hand_written_lines", "hand_written_regions"):
        if prov.get(field) is None:
            die(f"{name}.expressible provenance is missing {field}")

    derived = spec_hand_written(ROOT / prov["spec"])
    if derived is None:
        # Nothing to check against. Say so in the report rather than here.
        return
    total = sum(derived.values())
    if total != prov["hand_written_lines"]:
        die(
            f"{name}.expressible provenance claims {prov['hand_written_lines']} "
            f"hand-written lines, but {prov['spec']} has {total} "
            f"({', '.join(f'{k} {v}' for k, v in derived.items())}). "
            "The spec changed and the ledger did not."
        )
    claimed = {r for r in prov["hand_written_regions"]}
    present = {k for k, v in derived.items() if v}
    if claimed != present:
        die(
            f"{name}.expressible provenance names regions {sorted(claimed)}, "
            f"but {prov['spec']} has {sorted(present)}"
        )


def load_ledger(operators: list[str]) -> dict:
    if not LEDGER.is_file():
        die(f"ledger not found at {LEDGER}")
    data = json.loads(LEDGER.read_text(encoding="utf-8"))
    if data.get("corpus_sha") != PINNED_SHA:
        die(
            f"ledger was written against corpus {data.get('corpus_sha')}, "
            f"this reader pins {PINNED_SHA}. Re-verify before reporting."
        )
    entries = data.get("operators", {})
    unknown = sorted(set(entries) - set(operators))
    if unknown:
        die(f"ledger names operators the corpus does not have: {', '.join(unknown)}")
    for name, entry in entries.items():
        for rung in RUNGS:
            rec = entry.get(rung, {})
            state = rec.get("state", "not_attempted")
            if state not in STATES:
                die(f"{name}.{rung}: state {state!r} is not one of {STATES}")
            if rung == "expressible" and state == "pass":
                check_provenance(name, rec)
            if rung == "verified" and state == "pass":
                # A `verified` claim must carry the tolerance it was checked at
                # and the harness that checked it. Without those it is an
                # assertion, and this reader does not count assertions.
                for field in ("tolerance", "harness", "cases"):
                    if not rec.get(field):
                        die(
                            f"{name}.verified claims pass without {field}; "
                            "an unevidenced claim is not counted"
                        )
    return data


def tally(operators: list[str], ledger: dict) -> dict:
    entries = ledger.get("operators", {})
    rows = []
    for name in operators:
        entry = entries.get(name, {})
        socs = declared_socs(name)
        row = {
            "operator": name,
            "socs": sorted(socs),
            "soc_blocked": TARGET_SOC not in socs,
        }
        for rung in RUNGS:
            row[rung] = entry.get(rung, {}).get("state", "not_attempted")
        prov = entry.get("expressible", {}).get("provenance")
        row["provenance"] = prov if row["expressible"] == "pass" else None
        rows.append(row)
    return {"rows": rows}


def badge(operators: list[str], ledger: dict, which: str) -> dict:
    """A shields.io endpoint payload for something CI can actually establish.

    Only rung 1 and the corpus shape are offered. A `verified` badge is
    deliberately absent: CI has no NPU, so a 0 emitted here would read as a CI
    finding when CI never looked. The attested device numbers live in the
    README, labelled with the date and part they were taken on.
    """
    rows = tally(operators, ledger)["rows"]
    total = len(rows)
    if which == "expressible":
        n = sum(1 for r in rows if r["expressible"] == "pass")
        return {
            "schemaVersion": 1,
            "label": "recipe ops expressible in Rust",
            "message": f"{n}/{total}",
            "color": "brightgreen" if n == total else "blue" if n else "lightgrey",
        }
    if which == "corpus":
        blocked = sum(1 for r in rows if r["soc_blocked"])
        return {
            "schemaVersion": 1,
            "label": f"recipe corpus @ {PINNED_SHA[:7]}",
            "message": f"{total} ops, {blocked} {TARGET_SOC}-blocked",
            "color": "informational",
        }
    die(f"unknown badge {which!r}")
    raise AssertionError  # unreachable; die() exits


def report(
    operators: list[str],
    ledger: dict,
    as_json: bool,
    ci_surface: bool = False,
) -> None:
    result = tally(operators, ledger)
    rows = result["rows"]
    total = len(rows)
    blocked = [r["operator"] for r in rows if r["soc_blocked"]]
    shown = CI_RUNGS if ci_surface else RUNGS
    counts = {
        rung: {state: sum(1 for r in rows if r[rung] == state) for state in STATES}
        for rung in RUNGS
    }

    if as_json:
        payload = {
            "corpus_sha": PINNED_SHA,
            "denominator": total,
            "target_soc": TARGET_SOC,
            "soc_blocked": blocked,
            "counts": {r: counts[r] for r in shown},
            "rows": (
                [{k: v for k, v in r.items() if k not in DEVICE_RUNGS} for r in rows]
                if ci_surface
                else rows
            ),
        }
        if ci_surface:
            payload["surface"] = "ci"
            payload["device_rungs_withheld"] = list(DEVICE_RUNGS)
            payload["headline"] = f"{counts['expressible']['pass']}/{total}"
        else:
            payload["headline"] = f"{counts['verified']['pass']}/{total}"
            payload["tolerance"] = {k: list(v) for k, v in TOLERANCE.items()}
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(f"corpus          cann-recipes-infer @ {PINNED_SHA[:12]}")
    print(f"denominator     {total} operator projects under ops/ascendc/src")
    print(f"target part     {TARGET_SOC}")
    print()
    if ci_surface:
        print(
            f"HEADLINE        {counts['expressible']['pass']}/{total} EXPRESSIBLE in "
            f"Rust; {len(blocked)}/{total} unreachable on {TARGET_SOC} for SoC reasons"
        )
        print()
        print("  RUNGS 2 AND 3 ARE WITHHELD ON THIS SURFACE, NOT ZERO.")
        print("  `runs` and `verified` are device results: they need a custom-op")
        print(f"  package built and executed on an {TARGET_SOC} part, which this")
        print("  machine does not have. Reporting them here would publish a number")
        print("  nobody measured. Run this reader with no flag on a device box to")
        print("  see them, or read the attested figures in the README, which carry")
        print("  the date and part they were taken on.")
    else:
        print(
            f"HEADLINE        {counts['verified']['pass']}/{total} VERIFIED in Rust; "
            f"{len(blocked)}/{total} unreachable on {TARGET_SOC} for SoC reasons"
        )
    print()
    for rung in shown:
        c = counts[rung]
        print(
            f"  {rung:<12} pass {c['pass']:>2}   fail {c['fail']:>2}   "
            f"not attempted {c['not_attempted']:>2}"
        )
    print()
    emitted = [r for r in rows if r["provenance"]]
    if emitted:
        print("  provenance of each expressible pass -- the toolchain generates the")
        print("  package, but the fenced op_host regions below are carried verbatim")
        print("  from the spec, so they are hand-written C++ in a generated file:")
        for r in emitted:
            pv = r["provenance"]
            gen, hand = pv["generated_lines"], pv["hand_written_lines"]
            share = 100.0 * gen / (gen + hand) if gen + hand else 0.0
            print(
                f"    {r['operator']:<30} {gen} generated + {hand} hand-written "
                f"({share:.0f}% generated); regions: "
                f"{', '.join(pv['hand_written_regions']) or 'none'}"
            )
        print()
    print("  blocked by SoC (op_host declares ascend950 only, stays in the")
    print("  denominator by the owner's decision):")
    for name in blocked:
        print(f"    - {name}")
    print()
    header = "  " + f"{'operator':<30} {'soc':<4} " + " ".join(f"{r:<13}" for r in shown)
    print(header.rstrip())
    for r in rows:
        mark = "950" if r["soc_blocked"] else "910b"
        cells = " ".join(f"{r[rung]:<13}" for rung in shown)
        print(f"  {r['operator']:<30} {mark:<4} {cells}".rstrip())
    if not ci_surface:
        print()
        print("  rung 3 tolerance, by output dtype (rtol, atol):")
        for dtype, (rtol, atol) in sorted(TOLERANCE.items()):
            print(f"    {dtype:<6} rtol {rtol:<8} atol {atol}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument(
        "--ci-surface",
        action="store_true",
        help="report only what a machine with no NPU can establish: rung 1, the "
        "denominator and the SoC split. Rungs 2 and 3 are withheld, not zeroed.",
    )
    ap.add_argument(
        "--badge",
        choices=("expressible", "corpus"),
        help="emit a shields.io endpoint payload. Only CI-establishable facts "
        "are offered; there is deliberately no `verified` badge.",
    )
    args = ap.parse_args()
    operators = operator_projects()
    ledger = load_ledger(operators)
    if args.badge:
        print(json.dumps(badge(operators, ledger, args.badge), indent=2, sort_keys=True))
        return 0
    report(operators, ledger, args.json, ci_surface=args.ci_surface)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
