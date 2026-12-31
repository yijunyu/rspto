"""The perf reader must refuse before it reports.

Every test here is about a REFUSAL. The happy path is one test; the other eight
pin the cases where a number would be wrong and the reader has to decline to
produce one. That ratio is deliberate -- a reader whose only tested behaviour is
"prints a ratio" will happily print a wrong one.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
READER = ROOT / "tools" / "recipe_rust_perf.py"
LEDGER = ROOT / "bench" / "recipes" / "rust_perf.json"
CORPUS = ROOT / "third_party" / "cann-recipes-infer" / "ops" / "ascendc" / "src"

pytestmark = pytest.mark.skipif(
    not CORPUS.is_dir(),
    reason="corpus submodule not checked out; the reader derives its "
    "denominator from it and refuses without it",
)


def run(ledger_text=None, tmp_path=None, extra=()):
    """Run the reader, optionally against a patched ledger."""
    env_ledger = LEDGER
    backup = None
    if ledger_text is not None:
        backup = LEDGER.read_text(encoding="utf-8")
        LEDGER.write_text(ledger_text, encoding="utf-8")
    try:
        return subprocess.run(
            [sys.executable, str(READER), *extra],
            capture_output=True, text=True, cwd=ROOT,
        )
    finally:
        if backup is not None:
            LEDGER.write_text(backup, encoding="utf-8")
        assert env_ledger.is_file()


def ledger_dict():
    return json.loads(LEDGER.read_text(encoding="utf-8"))


def test_baseline_reports_and_exits_zero():
    r = run()
    assert r.returncode == 0, r.stderr
    assert "HEADLINE" in r.stdout


def test_denominator_is_24_and_soc_split_is_8():
    r = run(extra=["--json"])
    data = json.loads(r.stdout)
    assert data["denominator"] == 24
    assert data["states"]["soc_blocked"] == 8


def test_no_operator_counts_without_a_control():
    """The headline must be 0 while `_control` is absent, whatever is measured."""
    led = ledger_dict()
    assert "_control" not in led
    led["operators"]["hc_pre"] = {
        "state": "measured",
        "cases": [{"before": 100.0, "after": 1.0}] * 50,  # a 100x claim
        "reason": None, "at": "test",
    }
    r = run(json.dumps(led), extra=["--json"])
    data = json.loads(r.stdout)
    assert data["control"] == "absent"
    assert data["headline"] == "0/24"
    row = next(x for x in data["rows"] if x["operator"] == "hc_pre")
    assert row["counts"] is False
    assert "uncalibrated" in row["verdict"]


def test_control_on_one_operator_is_refused():
    """_CONTROL_MIN_OPERATORS is 2; one operator cannot calibrate a cell."""
    led = ledger_dict()
    led["_control"] = {
        "sweep": "test", "sigma_common": 0.1, "sigma_per_case": 0.5,
        "per_operator": {"hc_pre": 0.5},
    }
    r = run(json.dumps(led), extra=["--json"])
    assert json.loads(r.stdout)["control"] == "absent"


def test_control_without_a_named_sweep_is_refused():
    led = ledger_dict()
    led["_control"] = {
        "sigma_common": 0.1, "sigma_per_case": 0.5,
        "per_operator": {"a": 0.5, "b": 0.4},
    }
    r = run(json.dumps(led), extra=["--json"])
    assert json.loads(r.stdout)["control"] == "absent"


def test_control_scores_with_the_largest_per_operator_sigma():
    """Conservative by construction: the widest residual any control showed."""
    led = ledger_dict()
    led["_control"] = {
        "sweep": "test", "sigma_common": 0.0, "sigma_per_case": 0.1,
        "per_operator": {"a": 0.1, "b": 1.4},  # 1.4 must win over the stated 0.1
    }
    led["operators"]["hc_pre"] = {
        "state": "measured", "cases": [{"before": 1.5, "after": 1.0}] * 4,
        "reason": None, "at": "test",
    }
    r = run(json.dumps(led), extra=["--json"])
    row = next(x for x in json.loads(r.stdout)["rows"] if x["operator"] == "hc_pre")
    assert row["sigma_per_case"] == 1.4
    # gm 1.5 with se = 1.4/2 = 0.7 gives -2SE = 1.5*exp(-1.4) = 0.37 < 1.05
    assert row["counts"] is False


def test_soc_blocked_cannot_be_overridden_by_the_ledger():
    """The corpus decides SoC reach, not the ledger."""
    led = ledger_dict()
    led["operators"]["kv_compress_epilog"] = {
        "state": "measured", "cases": [{"before": 2.0, "after": 1.0}],
        "reason": None, "at": "test",
    }
    r = run(json.dumps(led), extra=["--json"])
    row = next(x for x in json.loads(r.stdout)["rows"]
               if x["operator"] == "kv_compress_epilog")
    assert row["state"] == "soc_blocked"


def test_measured_without_cases_is_rejected():
    led = ledger_dict()
    led["operators"]["hc_pre"] = {"state": "measured", "cases": [],
                                  "reason": None, "at": "test"}
    r = run(json.dumps(led))
    assert r.returncode == 2
    assert "no cases" in r.stderr


def test_refused_without_a_reason_is_rejected():
    led = ledger_dict()
    led["operators"]["hc_pre"] = {"state": "refused", "cases": [],
                                  "reason": None, "at": "test"}
    r = run(json.dumps(led))
    assert r.returncode == 2
    assert "must say why" in r.stderr


def test_a_corpus_bump_is_refused_not_absorbed():
    led = ledger_dict()
    led["corpus_sha"] = "0" * 40
    r = run(json.dumps(led))
    assert r.returncode == 2
    assert "Re-verify" in r.stderr


def test_unknown_operator_in_the_ledger_is_refused():
    led = ledger_dict()
    led["operators"]["not_a_real_operator"] = {
        "state": "no_rust_impl", "cases": [], "reason": None, "at": None}
    r = run(json.dumps(led))
    assert r.returncode == 2
    assert "does not have" in r.stderr


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
