//! Shared by the per-corpus `*_corpus_matches_its_emitter` gates.
//!
//! One helper, because the same question is asked by three gates and a fourth
//! would ask it too: when `rspto` refuses a kernel, is a checked-in `.pto`
//! beside it a stale artefact nobody noticed, or a retained one the corpus
//! deliberately does not claim?
//!
//! The manifest answers it. A kernel the emitter cannot reach carries a
//! `pto_refused` string naming the bound it hits, and the corpus keeps the
//! `.pto` an older emitter produced -- `deepseek_v41`'s argmax entry says so in
//! as many words: "the AscendC per-row arm carries this kernel. Its .pto is NOT
//! claimed." Eight kernels across the three model corpora are in that state.
//!
//! So the gate's rule is not "a refused kernel has no `.pto`" but "a refused
//! kernel's `.pto` is DECLARED unclaimed". That is the stronger rule: it still
//! fails on a `.pto` left behind by accident, and it additionally fails when a
//! refusal is undeclared, which the old spelling could not see at all.

use std::collections::BTreeSet;
use std::path::Path;

/// Kernel stems whose manifest entry carries a non-empty `pto_refused`.
///
/// Parsed by indentation rather than with a JSON dependency, matching the
/// AscendC gate's reader: the manifests are written one kernel per object, the
/// `kernels` map at one indent unit and a kernel's own fields at three. The
/// unit is derived from the file because `bench/engine/manifest.json` is
/// written with `indent=1` where the model corpora use `indent=2`.
pub fn declared_pto_refusals(root: &Path) -> BTreeSet<String> {
    let text = std::fs::read_to_string(root.join("manifest.json"))
        .unwrap_or_else(|e| panic!("{}: {e}", root.join("manifest.json").display()));
    let unit = text
        .lines()
        .filter_map(|l| {
            let depth = l.len() - l.trim_start_matches(' ').len();
            (depth > 0 && l.trim_start().starts_with('"')).then_some(depth)
        })
        .min()
        .unwrap_or_else(|| panic!("{}: no indented field at all", root.display()));
    let (one, two, three) = (" ".repeat(unit), " ".repeat(2 * unit), " ".repeat(3 * unit));

    let mut out = BTreeSet::new();
    let mut stem = String::new();
    let mut in_kernels = false;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(&format!("{one}\"")) {
            in_kernels = rest.starts_with("kernels\": {");
            continue;
        }
        if !in_kernels {
            continue;
        }
        if let Some(rest) = line.strip_prefix(&format!("{two}\"")) {
            if let Some(name) = rest.strip_suffix("\": {") {
                stem = name.to_string();
                continue;
            }
        }
        if let Some(rest) = line.strip_prefix(&format!("{three}\"pto_refused\": \"")) {
            // An empty string is not a declaration: it names no bound.
            if rest.split('"').next().is_some_and(|v| !v.is_empty()) {
                assert!(
                    !stem.is_empty(),
                    "{}: a `pto_refused` at kernel-field depth before any kernel entry",
                    root.display()
                );
                out.insert(stem.clone());
            }
        }
    }
    out
}
