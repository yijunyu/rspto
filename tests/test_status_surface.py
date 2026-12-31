"""The published status surface must agree with the readers.

Three things claim the project's coverage in public: the README's Status
block, the committed shields.io badge payloads, and CI's step summary. All
three are copies. A copy drifts, and a drifted copy is worse than none,
because a reader trusts a number on a badge more than one they computed.

So every published figure is re-derived here from the readers and compared.
These tests fail when someone edits a ledger and forgets the badge, or edits
the README by hand.

The second theme is the device boundary. CI has no NPU, so rungs 2 (`runs`)
and 3 (`verified`), and the whole perf reader, cannot be established there.
`--ci-surface` exists to withhold them. The tests below pin that it WITHHOLDS
rather than ZEROES -- a zero published by CI would read as a CI finding, and
the distinction between "nobody looked" and "we looked and it was nothing" is
the one this repository is most at risk of losing.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "tools" / "recipe_rust_coverage.py"
PERF = ROOT / "tools" / "recipe_rust_perf.py"
BADGES = ROOT / "bench" / "recipes" / "badges"
README = ROOT / "README.md"
CORPUS = ROOT / "third_party" / "cann-recipes-infer" / "ops" / "ascendc" / "src"

needs_corpus = pytest.mark.skipif(
    not CORPUS.is_dir(),
    reason="corpus submodule not checked out; the readers derive their "
    "denominator from it and refuse without it",
)


def reader(tool: Path, *args: str) -> str:
    out = subprocess.run(
        [sys.executable, str(tool), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, f"{tool.name} {args} exited {out.returncode}:\n{out.stderr}"
    return out.stdout


def status_block() -> str:
    text = README.read_text(encoding="utf-8")
    start = text.index("<!-- STATUS:BEGIN")
    end = text.index("<!-- STATUS:END")
    return text[start:end]


def readme_figure(label: str) -> str:
    """Pull `| <label> | <value> |` out of the Status block's tables."""
    row = re.search(
        rf"^\|\s*{re.escape(label)}\s*\|\s*([^|]+?)\s*\|", status_block(), re.M
    )
    assert row, f"no Status row labelled {label!r}"
    return row.group(1)


# --- the badges are current -------------------------------------------------


@needs_corpus
@pytest.mark.parametrize("which", ("expressible", "corpus"))
def test_committed_badge_matches_what_the_reader_emits_now(which):
    """A stale badge is a false public claim, so regenerate and compare."""
    committed = json.loads((BADGES / f"{which}.json").read_text(encoding="utf-8"))
    fresh = json.loads(reader(COVERAGE, "--badge", which))
    assert committed == fresh, (
        f"bench/recipes/badges/{which}.json is stale. Regenerate it:\n"
        f"  python3 tools/recipe_rust_coverage.py --badge {which} "
        f"> bench/recipes/badges/{which}.json"
    )


@pytest.mark.parametrize("which", ("expressible", "corpus"))
def test_badge_payload_is_a_valid_shields_endpoint(which):
    """shields.io renders an error image, not a failure, for a bad payload."""
    payload = json.loads((BADGES / f"{which}.json").read_text(encoding="utf-8"))
    assert payload["schemaVersion"] == 1
    assert isinstance(payload["label"], str) and payload["label"]
    assert isinstance(payload["message"], str) and payload["message"]


def test_no_badge_publishes_a_device_rung():
    """CI must not badge `runs` or `verified`: it never looked.

    A `verified 0/24` badge emitted by a device-free runner reads as a CI
    finding. The attested device figures belong in the README, labelled with
    the date and part they were taken on, not on a CI-emitted badge.
    """
    for path in BADGES.glob("*.json"):
        label = json.loads(path.read_text(encoding="utf-8"))["label"].lower()
        assert "verified" not in label, f"{path.name} badges a device rung"
        assert "runs" not in label.split(), f"{path.name} badges a device rung"
    assert not (BADGES / "verified.json").exists()
    assert not (BADGES / "perf.json").exists()


# --- the README agrees with the readers -------------------------------------


@needs_corpus
def test_readme_rung_figures_match_the_coverage_reader():
    data = json.loads(reader(COVERAGE, "--json"))
    total = data["denominator"]
    for rung in ("expressible", "runs", "verified"):
        got = data["counts"][rung]["pass"]
        assert readme_figure(f"rung 1 `{rung}`" if rung == "expressible" else
                             f"rung 2 `{rung}`" if rung == "runs" else
                             f"rung 3 `{rung}`") == f"{got} / {total}"


@needs_corpus
def test_readme_soc_blocked_figure_matches_the_corpus():
    data = json.loads(reader(COVERAGE, "--json"))
    blocked = len(data["soc_blocked"])
    label = "`ascend910b`-blocked (declare `ascend950` only)"
    assert readme_figure(label) == f"{blocked} / {data['denominator']}"


@needs_corpus
def test_readme_perf_figure_matches_the_perf_reader():
    data = json.loads(reader(PERF, "--json"))
    assert readme_figure("P, before/after ≥ 1.05× by −2SE") == data["headline"].replace(
        "/", " / "
    )


def test_readme_names_the_attestation_date_and_host_from_the_ledgers():
    """An attested figure without its date and part is not attested."""
    block = status_block()
    for name in ("rust_coverage", "rust_perf"):
        ledger = json.loads(
            (ROOT / "bench" / "recipes" / f"{name}.json").read_text(encoding="utf-8")
        )
        assert ledger["baseline_taken"] in block, f"{name}: date missing from README"
        assert f"`{ledger['attested_host']}`" in block, f"{name}: host missing"


def test_readme_says_ci_republishes_rather_than_verifies():
    """The one sentence that keeps a badge from being read as a measurement."""
    block = status_block()
    assert "CI has no" in block and "NPU" in block
    assert "not measured by CI" in block
    assert "re-publishes" in block


# --- --ci-surface withholds, it does not zero -------------------------------


@needs_corpus
def test_ci_surface_withholds_the_device_rungs_from_json():
    data = json.loads(reader(COVERAGE, "--json", "--ci-surface"))
    assert data["surface"] == "ci"
    assert data["device_rungs_withheld"] == ["runs", "verified"]
    assert set(data["counts"]) == {"expressible"}
    for row in data["rows"]:
        assert "runs" not in row and "verified" not in row


@needs_corpus
def test_ci_surface_headline_is_rung_one_not_rung_three():
    full = json.loads(reader(COVERAGE, "--json"))
    ci = json.loads(reader(COVERAGE, "--json", "--ci-surface"))
    total = full["denominator"]
    assert ci["headline"] == f"{full['counts']['expressible']['pass']}/{total}"
    assert full["headline"] == f"{full['counts']['verified']['pass']}/{total}"


@needs_corpus
def test_ci_surface_says_why_the_rungs_are_absent():
    """Silence would read as zero; the text has to name the reason."""
    text = reader(COVERAGE, "--ci-surface")
    assert "WITHHELD ON THIS SURFACE, NOT ZERO" in text
    assert "device results" in text
    assert "verified" not in text.split("WITHHELD")[0].lower().replace(
        "verified in rust", ""
    )


@needs_corpus
def test_default_surface_still_reports_all_three_rungs():
    """The CI switch must not amputate the reader for everyone else."""
    text = reader(COVERAGE)
    for rung in ("expressible", "runs", "verified"):
        assert re.search(rf"^\s+{rung}\s+pass", text, re.M), f"{rung} missing"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
