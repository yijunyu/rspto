"""The coverage reader must refuse rather than report a comfortable number.

Every test here is about a way the KPI could quietly become wrong: a corpus
bump that moves the denominator, a `verified` claim with no evidence behind it,
a ledger that has drifted from the corpus, and -- the one that matters most for
reading the number honestly -- "not attempted" being counted as "failed".
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
READER = ROOT / "tools" / "recipe_rust_coverage.py"
LEDGER = ROOT / "bench" / "recipes" / "rust_coverage.json"
CORPUS = ROOT / "third_party" / "cann-recipes-infer"

needs_corpus = pytest.mark.skipif(
    not (CORPUS / "ops" / "ascendc" / "src").is_dir(),
    reason="corpus submodule not initialised: "
    "git submodule update --init third_party/cann-recipes-infer",
)


def run(*args, ledger_text: str | None = None, tmp_path: Path | None = None):
    """Run the reader, optionally against a doctored copy of the ledger."""
    if ledger_text is None:
        return subprocess.run(
            [sys.executable, str(READER), *args],
            capture_output=True, text=True, timeout=300,
        )
    # Swap the ledger in place and restore it, so the reader resolves its own
    # paths exactly as it does in production.
    original = LEDGER.read_text(encoding="utf-8")
    try:
        LEDGER.write_text(ledger_text, encoding="utf-8")
        return subprocess.run(
            [sys.executable, str(READER), *args],
            capture_output=True, text=True, timeout=300,
        )
    finally:
        LEDGER.write_text(original, encoding="utf-8")


@needs_corpus
def test_the_denominator_is_twentyfour_and_comes_from_the_corpus():
    out = run("--json")
    assert out.returncode == 0, out.stderr
    data = json.loads(out.stdout)
    assert data["denominator"] == 24
    # Derived, not declared: the directories really are there with both halves.
    ops = ROOT / "third_party/cann-recipes-infer/ops/ascendc/src"
    counted = [
        d.name for d in ops.iterdir()
        if d.is_dir() and (d / "op_host").is_dir() and (d / "op_kernel").is_dir()
    ]
    assert len(counted) == 24
    assert sorted(r["operator"] for r in data["rows"]) == sorted(counted)


@needs_corpus
def test_the_soc_blocked_subset_is_derived_and_is_the_expected_eight():
    """These 8 declare ascend950 only, so they cannot build for the part this
    campaign measures on. They stay in the denominator by the owner's decision,
    which is exactly why the reader has to keep saying so."""
    out = run("--json")
    data = json.loads(out.stdout)
    assert sorted(data["soc_blocked"]) == [
        "grouped_situ_mx_quant",
        "indexer_compress_epilog",
        "kv_compress_epilog",
        "kv_compress_epilog_v2",
        "moe_init_routing_group_quant",
        "partial_rotary_mul_quant",
        "situ_and_mul_sparse",
        "swiglu_group_quant",
    ]
    assert len(data["soc_blocked"]) == 8


@needs_corpus
def test_not_attempted_is_never_counted_as_failed():
    """The failure this guards: a reader that reports "0 passed out of 24" for
    a corpus nobody has started and for a corpus where everything broke. Those
    are the same ratio and opposite situations."""
    out = run("--json")
    data = json.loads(out.stdout)
    for rung in ("expressible", "runs", "verified"):
        c = data["counts"][rung]
        assert set(c) == {"not_attempted", "pass", "fail"}
        assert c["not_attempted"] + c["pass"] + c["fail"] == data["denominator"]
    # The baseline: nothing tried, so nothing failed.
    assert data["counts"]["verified"]["fail"] == 0


@needs_corpus
def test_the_headline_is_the_verified_rung():
    out = run("--json")
    data = json.loads(out.stdout)
    n = data["counts"]["verified"]["pass"]
    assert data["headline"] == f"{n}/{data['denominator']}"


@needs_corpus
def test_a_verified_claim_without_evidence_is_refused():
    """A `pass` at rung 3 has to name the tolerance, the harness and the cases.
    Without them it is an assertion, and the reader must exit 2 rather than
    count it."""
    doc = json.loads(LEDGER.read_text(encoding="utf-8"))
    doc["operators"]["hc_pre"]["verified"] = {"state": "pass"}
    out = run("--json", ledger_text=json.dumps(doc))
    assert out.returncode == 2
    assert "without tolerance" in out.stderr


@needs_corpus
def test_a_ledger_naming_an_operator_the_corpus_lacks_is_refused():
    doc = json.loads(LEDGER.read_text(encoding="utf-8"))
    doc["operators"]["not_a_real_operator"] = {
        "expressible": {"state": "not_attempted"},
        "runs": {"state": "not_attempted"},
        "verified": {"state": "not_attempted"},
    }
    out = run("--json", ledger_text=json.dumps(doc))
    assert out.returncode == 2
    assert "not_a_real_operator" in out.stderr


@needs_corpus
def test_a_ledger_written_against_another_corpus_is_refused():
    """A corpus bump must invalidate the evidence, not silently inherit it."""
    doc = json.loads(LEDGER.read_text(encoding="utf-8"))
    doc["corpus_sha"] = "0" * 40
    out = run("--json", ledger_text=json.dumps(doc))
    assert out.returncode == 2
    assert "Re-verify" in out.stderr


@needs_corpus
def test_the_tolerance_is_stated_per_dtype():
    """Rung 3 is "matches the recipe"; without a published tolerance that
    sentence has no content. Quantised outputs are exact by construction."""
    out = run("--json")
    data = json.loads(out.stdout)
    tol = data["tolerance"]
    assert set(tol) >= {"fp32", "bf16", "fp16", "int8", "int32"}
    assert tol["int8"] == [0.0, 0.0]
    assert tol["int32"] == [0.0, 0.0]
    assert tol["bf16"][0] > tol["fp32"][0]


@needs_corpus
def test_an_expressible_pass_without_provenance_is_refused():
    """"The toolchain emitted this" and "the toolchain emitted this except for
    the lines I wrote" are different claims. Without provenance the ledger is
    read as the stronger one, so the reader refuses it."""
    doc = json.loads(LEDGER.read_text(encoding="utf-8"))
    entry = doc["operators"]["scatter_nd_update_asc"]["expressible"]
    assert entry["state"] == "pass", "fixture assumes this operator is the pass"
    del entry["provenance"]
    out = run("--json", ledger_text=json.dumps(doc))
    assert out.returncode == 2
    assert "provenance" in out.stderr


@needs_corpus
def test_a_provenance_that_disagrees_with_its_spec_is_refused():
    """The hand-written count is DERIVED from the spec's fenced blocks, not
    believed. Editing the spec without updating the ledger must be loud --
    this check already caught a real off-by-one of one line per block."""
    doc = json.loads(LEDGER.read_text(encoding="utf-8"))
    doc["operators"]["scatter_nd_update_asc"]["expressible"]["provenance"][
        "hand_written_lines"
    ] = 1
    out = run("--json", ledger_text=json.dumps(doc))
    assert out.returncode == 2
    assert "hand-written lines" in out.stderr


@needs_corpus
def test_a_provenance_naming_the_wrong_regions_is_refused():
    """A region list that does not match the spec's fenced blocks means the
    ledger is describing a different artefact than the one on disk."""
    doc = json.loads(LEDGER.read_text(encoding="utf-8"))
    doc["operators"]["scatter_nd_update_asc"]["expressible"]["provenance"][
        "hand_written_regions"
    ] = ["tiling_body"]
    out = run("--json", ledger_text=json.dumps(doc))
    assert out.returncode == 2
    assert "regions" in out.stderr


@needs_corpus
def test_the_report_states_how_much_of_each_pass_was_generated():
    """A reader of the headline must be able to see, without opening the
    ledger, that the package was not wholly emitted."""
    out = run("--json")
    data = json.loads(out.stdout)
    row = next(r for r in data["rows"] if r["operator"] == "scatter_nd_update_asc")
    prov = row["provenance"]
    assert prov["hand_written_lines"] > 0
    assert prov["generated_lines"] > prov["hand_written_lines"]
    assert set(prov["hand_written_regions"]) == {"validate_body", "tiling_body"}
    # And in the human report, not only the JSON.
    text = run().stdout
    assert "hand-written" in text
    assert "generated" in text


def test_every_expressible_pass_in_the_ledger_carries_provenance():
    """Runs without the submodule, so a fresh clone catches a pass added
    without its provenance before CI ever reaches the corpus."""
    doc = json.loads(LEDGER.read_text(encoding="utf-8"))
    for name, entry in doc["operators"].items():
        if entry["expressible"]["state"] != "pass":
            continue
        prov = entry["expressible"].get("provenance")
        assert prov, f"{name}: expressible pass with no provenance"
        for field in ("spec", "generated_lines", "hand_written_lines",
                      "hand_written_regions"):
            assert prov.get(field) is not None, f"{name}: provenance lacks {field}"
        assert (ROOT / prov["spec"]).is_file(), f"{name}: spec {prov['spec']} missing"


def test_the_ledger_is_valid_json_with_one_entry_per_operator():
    """Runs without the submodule: the ledger is a repository file and its
    shape should be checkable on a fresh clone."""
    doc = json.loads(LEDGER.read_text(encoding="utf-8"))
    assert doc["corpus_sha"] == "8d0bbec801891d638f5f20e3b118ad612cf63b86"
    assert len(doc["operators"]) == 24
    for name, entry in doc["operators"].items():
        for rung in ("expressible", "runs", "verified"):
            assert entry[rung]["state"] in ("not_attempted", "pass", "fail"), name


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
