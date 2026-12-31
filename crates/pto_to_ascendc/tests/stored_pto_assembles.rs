//! Every `.pto` the corpus stores must assemble.
//!
//! The corpus already had a byte-identity gate over its PTO: re-run the
//! emitter, compare against the stored file. That gate is sound, it was green,
//! and three of the stored artefacts did not parse. It cannot see them,
//! because it compares the emitter's output to the file the emitter wrote --
//! when an emitter produces something invalid, both sides hold the SAME invalid
//! text and the comparison succeeds. **Reproducibility is not validity**, and
//! a second gate is needed to say so.
//!
//! This is a cargo integration test rather than a lint script on purpose. The
//! assembler reaches the corpus through `pto-to-ascendc`, whose path cargo
//! supplies here; the same check written as a `pre-commit` hook would need a
//! release build that the hook job does not do, and a gate that cannot run is
//! worse than no gate because it reports a pass.
//!
//! # What this gate found, and what it cost to close
//!
//! `KNOWN_INVALID` is now EMPTY: every stored artefact assembles. It got there
//! by fixing five emitter defects, and the list is kept (rather than deleted
//! with the defects) because it is the mechanism that retires an entry. When a
//! defect is recorded here the test asserts it STILL fails, so a fix flips this
//! file and tells whoever fixed it to check the artefact in and drop the entry.
//! An entry with no test behind it outlives the defect it was written for.
//!
//! The three recorded artefacts named two defects, and both were the FIRST
//! blocker rather than the whole of it. Each fix uncovered the next:
//!
//! `pto.tci`
//!   1. `{descending = false}` sat inside the `ins(...)` operand list, where
//!      MLIR's parser wants `:`. Moved onto the op, after `outs(...)`.
//!   2. the index tile was `ui32` while the start scalar is
//!      `arith.constant : i32`, and the op's verifier requires them to be the
//!      same type. Now `i32`.
//!
//! the topk composition (behind the same two `tci` artefacts)
//!   3. `pto.tgather` with a mask pattern requires an `axis`; `row` is the only
//!      direction the verifier accepts for this 2:1 gather.
//!   4. the `1×k` result tile with `k=6` is 24 bytes and cannot be allocated at
//!      all: a row must be 32-byte aligned. The tile is now padded with `v_col`
//!      carrying the logical width.
//!   5. `pto.tmov` refuses `1×cols → 1×k`; ptoas does not truncate a vector
//!      tile. The head extract is `pto.textract` at (0, 0).
//!
//! `attention_gqa`
//!   6. the arm reused the whole-operand partition view for a per-head use, so
//!      one SSA value carried `<32x64xf32>` and `<16x64xf32>`. The per-head
//!      view is built at `s×d` unless the tile's own view already matches.
//!   7. with that view fixed, the store moved the whole `s*heads_q × d` output
//!      view out of an `s×d` tile. The result is now registered as covering
//!      only its own extent, so the destination view is `s×d`.
//!
//! None of those settled what the emitted kernels COMPUTE. Fixes 3-5 are forced
//! by the assembler, not chosen, and the topk arm's `P1010` polarity is still
//! unresolved -- see the doc comment on `translate_topk`. This gate is about
//! whether the text parses, and nothing here widens it into a correctness claim.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Stored artefacts that do NOT assemble, each with the defect it demonstrates
/// and the assembler text that proves it is still THAT defect.
///
/// Empty: every stored artefact assembles. Keep the list and the tests below --
/// they are how the next defect gets recorded without being mistaken for a
/// fixed one.
const KNOWN_INVALID: &[(&str, &str, &str)] = &[];

fn bench_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../bench")
        .canonicalize()
        .expect("the bench corpus must be reachable from this crate")
}

fn stored() -> Vec<PathBuf> {
    let root = bench_root();
    let mut out = Vec::new();
    for corpus in std::fs::read_dir(&root)
        .expect("bench is readable")
        .flatten()
    {
        let pto = corpus.path().join("pto");
        if !pto.is_dir() {
            continue;
        }
        for sub in [pto.clone(), pto.join("fixed")] {
            if !sub.is_dir() {
                continue;
            }
            for e in std::fs::read_dir(&sub)
                .expect("a pto dir is readable")
                .flatten()
            {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "pto") {
                    out.push(p);
                }
            }
        }
    }
    out.sort();
    out
}

/// Exit code 4 across these tools means UNAVAILABLE: a thing this route needs
/// is not installed. It is NOT "the input is bad", and conflating the two is
/// how a gate reports a corpus defect when the real news is a missing tool.
const UNAVAILABLE: i32 = 4;

enum Assembly {
    Ok,
    /// The assembler ran and refused the artefact. This is a real finding.
    Refused(String),
    /// No assembler here, so nothing was measured. Not a finding either way.
    NoAssembler(String),
}

fn assembles(src: &Path) -> Assembly {
    let out = Command::new(env!("CARGO_BIN_EXE_pto-to-ascendc"))
        .arg(src)
        .arg("-o")
        .arg("/dev/null")
        .output()
        .expect("pto-to-ascendc runs");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    if out.status.success() {
        Assembly::Ok
    } else if out.status.code() == Some(UNAVAILABLE) {
        Assembly::NoAssembler(text)
    } else {
        Assembly::Refused(text)
    }
}

fn relative(p: &Path) -> String {
    let root = bench_root();
    p.strip_prefix(&root)
        .unwrap_or(p)
        .to_string_lossy()
        .replace('\\', "/")
}

#[test]
fn the_corpus_stores_pto_to_check() {
    // Guard against this file passing because it found nothing. A gate over an
    // empty list satisfies every assertion in it.
    let s = stored();
    assert!(
        s.len() >= 35,
        "only {} stored .pto found; the walker or the corpus broke",
        s.len()
    );
}

/// True when `ptoas` is absent, measured by asking the tool rather than by
/// looking for a binary ourselves -- the tool owns the search ($PTOAS, PATH)
/// and a second implementation here could disagree with it.
fn no_assembler_here() -> Option<String> {
    match stored().first().map(|p| assembles(p)) {
        Some(Assembly::NoAssembler(text)) => Some(text),
        _ => None,
    }
}

#[test]
fn every_stored_pto_assembles_or_is_a_recorded_defect() {
    // UNMEASURED IS NOT PASSED. Without `ptoas` this gate cannot say anything
    // about the corpus, and it used to report that as every artefact being
    // broken -- which is how a clean CI runner turned a missing tool into 40
    // corpus defects. Say plainly that nothing was measured, and stop.
    if let Some(why) = no_assembler_here() {
        eprintln!(
            "UNMEASURED: no `ptoas` on this machine, so whether the stored PTO \
             assembles was NOT checked. This is not a pass over the corpus.\n{}",
            why.trim()
        );
        return;
    }

    let mut unexpected_fail = Vec::new();
    let mut unexpected_pass = Vec::new();
    let mut expected_fail = 0;

    for path in stored() {
        let rel = relative(&path);
        let known = KNOWN_INVALID.iter().find(|(p, _, _)| *p == rel);

        match (assembles(&path), known) {
            (Assembly::Ok, Some((_, defect, _))) => unexpected_pass.push(format!(
                "{rel}: listed as invalid ({defect}) but it now assembles -- \
                 the emitter defect looks fixed, so drop it from KNOWN_INVALID"
            )),
            (Assembly::Refused(text), None) => {
                let first = text
                    .lines()
                    .find(|l| l.contains("error:"))
                    .unwrap_or_else(|| text.lines().last().unwrap_or(""));
                unexpected_fail.push(format!(
                    "{rel}: does not assemble and is not recorded: {first}"
                ));
            }
            (Assembly::Refused(_), Some(_)) => expected_fail += 1,
            (Assembly::Ok, None) => {}
            // The assembler vanished mid-walk: report rather than miscount.
            (Assembly::NoAssembler(text), _) => unexpected_fail.push(format!(
                "{rel}: the assembler became unavailable during the walk: {}",
                text.trim()
            )),
        }
    }

    assert!(unexpected_pass.is_empty(), "{}", unexpected_pass.join("\n"));
    assert!(
        unexpected_fail.is_empty(),
        "A stored .pto does not assemble. The byte-identity gate cannot catch this: \
         it compares the emitter's output to the file the emitter wrote, so an invalid \
         emission matches an invalid artefact.\n{}",
        unexpected_fail.join("\n")
    );
    assert_eq!(
        expected_fail,
        KNOWN_INVALID.len(),
        "every KNOWN_INVALID entry must be reached; {} of {} were",
        expected_fail,
        KNOWN_INVALID.len()
    );
}

#[test]
fn the_recorded_defects_still_fail_for_the_recorded_reason() {
    // Not merely "still fails". A refusal that changed cause is a different
    // defect wearing the same entry, and the failure that matters is one of
    // these quietly becoming a DIFFERENT problem while the list still claims to
    // describe it. `needle` is data, not a branch on the path, so recording a
    // new defect cannot accidentally assert the previous one's message.
    let root = bench_root();
    for (rel, _, needle) in KNOWN_INVALID {
        let path = root.join(rel);
        assert!(
            path.is_file(),
            "{rel}: recorded as invalid but the file is gone"
        );
        let text = match assembles(&path) {
            Assembly::Ok => panic!("{rel}: now assembles; drop it from KNOWN_INVALID"),
            Assembly::Refused(text) => text,
            // Same reasoning as the gate above: with no assembler, "still
            // fails for the recorded reason" is unmeasured, not confirmed.
            Assembly::NoAssembler(_) => {
                eprintln!("UNMEASURED: no `ptoas`, so {rel}'s recorded cause was not re-checked");
                continue;
            }
        };
        assert!(
            text.contains(needle),
            "{rel}: still fails, but not with `{needle}`. The cause changed, so the \
             recorded defect no longer describes it:\n{text}"
        );
    }

    // And the list being empty is itself asserted, so that "no recorded
    // defects" is a result this gate states rather than a list it forgot.
    assert!(
        KNOWN_INVALID.is_empty(),
        "{} artefact(s) are still recorded as invalid; the corpus is not yet \
         fully assembling",
        KNOWN_INVALID.len()
    );
}

/// The pin in the source must equal the pin in the file the source cites.
///
/// This is the drift that produced the previous two defects at once: the
/// constant said `v0.70`, the cited file said `v0.85`, and the error message
/// pointed at `toolchain/versions.env` -- a path that does not exist at this
/// repository's root, because the file lives in the pinned pypto submodule.
/// A doc comment naming a source of truth is not a check that the source was
/// read; this is.
#[test]
fn the_pinned_ptoas_matches_its_source_of_truth() {
    let env = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../third_party/pypto/toolchain/versions.env");
    if !env.is_file() {
        // The submodule is not initialised. Unmeasured, and said so: the
        // five main CI jobs deliberately do not fetch submodules, because
        // the workspace does not build against them.
        eprintln!(
            "UNMEASURED: {} is absent (pypto submodule not initialised), so the \
             ptoas pin was not cross-checked",
            env.display()
        );
        return;
    }
    let text = std::fs::read_to_string(&env).expect("versions.env is readable");
    let declared = text
        .lines()
        .find_map(|l| l.strip_prefix("PTOAS_VERSION="))
        .map(str::trim)
        .expect("versions.env declares PTOAS_VERSION");
    assert_eq!(
        PINNED_PTOAS_FOR_TEST, declared,
        "the assembler pin in pto-to-ascendc.rs is {PINNED_PTOAS_FOR_TEST}, but \
         third_party/pypto/toolchain/versions.env declares {declared}. One of \
         them is stale; the file is the source of truth."
    );
}

/// Mirrors `PINNED_PTOAS` in the binary, which an integration test cannot
/// import. Kept beside the test that uses it so the duplication is visible,
/// and asserted against the binary's own `--help` output below.
const PINNED_PTOAS_FOR_TEST: &str = "v0.85";

/// And the mirror must track the binary, or the test above checks a copy that
/// has itself gone stale.
#[test]
fn the_tests_mirror_of_the_pin_matches_the_binary() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin/pto-to-ascendc.rs");
    let text = std::fs::read_to_string(&src).expect("the binary's source is readable");
    let line = text
        .lines()
        .find(|l| l.contains("const PINNED_PTOAS:"))
        .expect("pto-to-ascendc.rs declares PINNED_PTOAS");
    assert!(
        line.contains(PINNED_PTOAS_FOR_TEST),
        "this test file mirrors the pin as {PINNED_PTOAS_FOR_TEST}, but the binary \
         declares: {line}"
    );
}
