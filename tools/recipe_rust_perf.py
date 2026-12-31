#!/usr/bin/env python3
"""Before/after device time: the Rust toolchain against the hand-written recipe.

THE SECOND KPI. `recipe_rust_coverage.py` asks how many of the corpus operators
the Rust toolchain can EXPRESS. This one asks, of those it can, how many it
runs at least as fast as the vendor's own hand-written AscendC. Coverage
without speed is a port; speed without coverage is a benchmark of one kernel.
Both readers share a denominator so the two numbers can be quoted side by side.

THE TWO ARMS
------------
    BEFORE  ops/ascendc/src/<op> -- the recipe's own hand-written AscendC,
            built from the corpus for ascend910b and installed as a custom-op
            package, called through ops/ascendc/torch_ops_extension.
    AFTER   the same operator emitted by the Rust toolchain, built and
            installed the same way, called through the same extension with the
            same inputs.

Both arms must run on the same chip, in the same session, under the same
profiler and the same parser, on shapes the recipe's own example harness
supplies. A case where any of those differs is REFUSED, not adjusted.

ADMISSIBLE CASE. All of:
  * the shape came from the operator's own `examples/test_npu_<op>.py`;
  * both arms ran in the same process against the same input tensors;
  * both produced a steady-state msprof reading under the cell below;
  * the AFTER arm's output passed the rewrite reader's rung-3 tolerance for
    that operator -- a faster kernel that returns different numbers is not a
    faster kernel.
Anything else is refused with a reason, and a refusal is never a zero.

THE CELL, shared with rust/bench/kernels/e_recipes910b.py in the campaign repo:
steady-state msprof on 910B2 (n_lo=1, n_hi=5, (T_hi-T_lo)/4, counters
AI_CORE + AI_VECTOR_CORE + MIX, device fixed).

THE COUNTING RULE IS UNCALIBRATED UNTIL A CONTROL EXISTS, AND THAT IS ENFORCED
------------------------------------------------------------------------------
An operator counts when its geomean clears the margin by more than two standard
errors of

    se = sqrt(sigma_common^2 + sigma_per_case^2 / N)

The SHAPE of that rule carries over from the campaign's existing cell. The
CONSTANTS do not. Those were calibrated against a different candidate arm
(PyPTO, not the Rust toolchain), and inheriting them would assert that two
different candidate arms have the same noise -- which is the one thing nobody
has measured. So this reader REFUSES to count any operator until the ledger
carries a `_control` block from a ref-vs-ref sweep in THIS cell: the identical
vendor kernel loaded into both arms, where the true ratio is 1.0 by
construction, on at least two operators, scored with the LARGEST per-operator
residual it was given.

One operator cannot calibrate a cell. The campaign's round 1008 measured the
same control on two operators and got 1.2377 and 0.8146 -- a 1.52x spread that
distribution-free tests could not separate from noise. Unsettled is the reason
for the two-operator floor, not an argument against it.

PER-OPERATOR STATES, which are not interchangeable:
    soc_blocked     op_host declares ascend950 only; cannot build on this part
    no_rust_impl    no Rust counterpart exists -- NOT ATTEMPTED
    build_failed    a Rust counterpart exists and did not build or install
    built_uncalled  a Rust counterpart built AND installed, but there is no
                    call path to it yet, so neither arm has run. Distinct from
                    build_failed (nothing is broken) and from no_rust_impl
                    (something real exists and is installed on the device).
    refused         both arms ran, and the gate refused the reading (say why)
    measured        a ratio with an error bar

`no_rust_impl` and `build_failed` are the distinction this reader exists to
keep. "We have not tried 23 of 24" and "we tried 23 and 23 broke" are the same
ratio and opposite situations.

Exit codes: 0 report produced; 2 the corpus or ledger is unusable. A refusal is
never a zero.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "third_party" / "cann-recipes-infer"
OPS = CORPUS / "ops" / "ascendc" / "src"
LEDGER = ROOT / "bench" / "recipes" / "rust_perf.json"

# Imported rather than restated: the denominator, the SoC test and the pinned
# corpus sha belong to one reader, and a second copy would be a second cell.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe_rust_coverage import (  # noqa: E402
    PINNED_SHA,
    TARGET_SOC,
    declared_socs,
    operator_projects,
)

CELL = (
    "steady-state msprof on 910B2 (n_lo=1, n_hi=5, diff/4, "
    "AI_CORE+AI_VECTOR_CORE+MIX, device fixed)"
)
MARGIN = 1.05
_SIGMAS_REQUIRED = 2.0
_CONTROL_MIN_OPERATORS = 2

STATES = (
    "soc_blocked",
    "no_rust_impl",
    "build_failed",
    "built_uncalled",
    "refused",
    "measured",
)


def die(msg: str) -> None:
    print(f"recipe_rust_perf: {msg}", file=sys.stderr)
    raise SystemExit(2)


def _geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def control_sigmas(ledger: dict):
    """Sigma pair for this cell, or None if no adequate control has been taken.

    Mirrors `e_recipes910b._control_sigmas`: the block must name the sweep that
    produced it, carry both terms, and carry `per_operator` with at least
    `_CONTROL_MIN_OPERATORS` entries. The pair returned uses the LARGEST
    per-operator residual, not the one the block advertises -- conservative
    whether or not the operators truly share a sigma.
    """
    ctl = ledger.get("_control")
    if not isinstance(ctl, dict):
        return None
    common, per_case = ctl.get("sigma_common"), ctl.get("sigma_per_case")
    if not (isinstance(common, (int, float)) and isinstance(per_case, (int, float))):
        return None
    if not ctl.get("sweep"):
        return None
    per_op = ctl.get("per_operator")
    if not isinstance(per_op, dict):
        return None
    measured = [float(v) for v in per_op.values() if isinstance(v, (int, float)) and v > 0]
    if len(measured) < _CONTROL_MIN_OPERATORS:
        return None
    return float(common), max(max(measured), float(per_case))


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
        state = entry.get("state")
        if state not in STATES:
            die(f"{name}: state {state!r} is not one of {STATES}")
        if state == "measured":
            cases = entry.get("cases")
            if not isinstance(cases, list) or not cases:
                die(f"{name} claims `measured` with no cases; not counted")
            for c in cases:
                if not (isinstance(c, dict) and c.get("before") and c.get("after")):
                    die(f"{name}: every measured case needs `before` and `after` times")
        if state == "refused" and not entry.get("reason"):
            die(f"{name} is `refused` without a reason; a refusal must say why")
    return data


def score(operators: list[str], ledger: dict) -> list[dict]:
    sigmas = control_sigmas(ledger)
    entries = ledger.get("operators", {})
    rows = []
    for name in operators:
        socs = declared_socs(name)
        entry = entries.get(name, {})
        state = entry.get("state", "no_rust_impl")
        # The corpus decides SoC reach, not the ledger -- an entry cannot talk
        # its way out of a part its op_host never names.
        if TARGET_SOC not in socs:
            state = "soc_blocked"
        row = {"operator": name, "state": state, "n": 0, "geomean": None,
               "lower": None, "counts": False, "verdict": ""}
        if state != "measured":
            row["verdict"] = entry.get("reason") or state
            rows.append(row)
            continue
        # ratio > 1 means the Rust arm is FASTER: before / after device time.
        ratios = [c["before"] / c["after"] for c in entry["cases"]]
        n = len(ratios)
        gm = _geomean(ratios)
        row.update(n=n, geomean=gm)
        if sigmas is None:
            row["verdict"] = "cell uncalibrated: no ref-vs-ref control"
            rows.append(row)
            continue
        sigma_common, sigma_per_case = sigmas
        se = math.sqrt(sigma_common ** 2 + sigma_per_case ** 2 / n)
        lower = gm * math.exp(-_SIGMAS_REQUIRED * se)
        row.update(se=se, lower=lower, counts=lower > MARGIN,
                   sigma_common=sigma_common, sigma_per_case=sigma_per_case,
                   verdict=("Rust beats the hand-written recipe" if lower > MARGIN
                            else "inside its own error bar" if gm > MARGIN else ""))
        rows.append(row)
    return rows


def report(operators: list[str], ledger: dict, as_json: bool) -> None:
    rows = score(operators, ledger)
    total = len(rows)
    counts = {s: sum(1 for r in rows if r["state"] == s) for s in STATES}
    headline = sum(1 for r in rows if r["counts"])
    sigmas = control_sigmas(ledger)

    if as_json:
        print(json.dumps({
            "corpus_sha": PINNED_SHA, "cell": CELL, "denominator": total,
            "target_soc": TARGET_SOC, "margin": MARGIN,
            "control": "calibrated" if sigmas else "absent",
            "headline": f"{headline}/{total}", "states": counts, "rows": rows,
        }, indent=2, sort_keys=True))
        return

    print(f"cell            {CELL}")
    print(f"corpus          cann-recipes-infer @ {PINNED_SHA[:12]}")
    print(f"denominator     {total} operator projects under ops/ascendc/src")
    print()
    print(f"HEADLINE        {headline}/{total} where the Rust toolchain is at "
          f"least {MARGIN}x the hand-written AscendC, by -2SE")
    print()
    if sigmas is None:
        print("CONTROL         ABSENT. The counting rule is uncalibrated for this")
        print("                cell, so no operator can count whatever it measured.")
        print(f"                Run a ref-vs-ref sweep on >= {_CONTROL_MIN_OPERATORS}")
        print("                operators and record it under `_control`.")
    else:
        print(f"control         sigma_common={sigmas[0]:.4f} sigma_per_case={sigmas[1]:.4f}")
    print()
    for s in STATES:
        print(f"  {s:<14} {counts[s]:>2}")
    print()
    print(f"  {'operator':<30} {'state':<14} {'n':<4} {'gm':<8} {'-2SE':<8} verdict")
    for r in rows:
        gm = f"{r['geomean']:.4f}" if r["geomean"] is not None else "-"
        lo = f"{r['lower']:.4f}" if r["lower"] is not None else "-"
        print(f"  {r['operator']:<30} {r['state']:<14} {r['n']:<4} {gm:<8} {lo:<8} {r['verdict']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()
    operators = operator_projects()
    report(operators, load_ledger(operators), args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
