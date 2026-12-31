//! Every shape lookup answers with a name `kernel()` can resolve.
//!
//! The `*_kernel_for` family returns a string that its callers hand straight to
//! `kernel()`, which matches on `KernelSpec::name`. A `KernelSpec` also carries a
//! `symbol` -- the mangled device symbol -- and the two are different strings for every
//! entry. Returning the symbol instead of the name therefore type-checks, reads
//! plausibly, and fails only at the launch site.
//!
//! It fails there in the WORST shape: the dispatcher's gate asks
//! `q2k_kernel_for(..).is_some()`, which is satisfied by any string at all, so the gate
//! OPENS and the launch then panics inside the routed-expert step. A capability probe
//! that cannot observe the capability it is probing is the defect this file pins.

use engine_ascend::device::{
    kernel, mx4pk_kernel_for, mxfp4_native_kernel_for, q2k_kernel_for, q8mv_kernel_for,
    w8a8_expert_kernels_for,
};

/// The shapes each lookup claims to answer, as (d_in, d_out) pairs. Taken from the match
/// arms rather than inferred, so a new arm that forgets to add a spec is caught here.
fn resolve_all(name: &'static str, shapes: &[(usize, usize)], f: fn(usize, usize) -> Option<&'static str>) {
    let mut answered = 0usize;
    for &(a, b) in shapes {
        let Some(k) = f(a, b) else { continue };
        answered += 1;
        assert!(
            kernel(k).is_ok(),
            "{name}({a}, {b}) answered {k:?}, which kernel() cannot resolve. The lookups \
             return a KernelSpec NAME; {k:?} is most likely the spec's SYMBOL. Callers hand \
             this string to kernel() directly, and the dispatcher's gate only checks \
             is_some(), so the gate opens and the launch panics."
        );
    }
    assert!(answered > 0, "{name} answered no shape at all, so this test proved nothing");
}

const SHAPES: &[(usize, usize)] = &[
    (4096, 2048),
    (2048, 4096),
    (5120, 2304),
    (2304, 5120),
    (4096, 1024),
    (1024, 32768),
    (4096, 512),
    (8192, 4096),
    (4096, 4096),
    (4096, 8192),
    (4096, 1536),
    (4096, 12288),
    (12288, 4096),
];

#[test]
fn every_shape_lookup_answers_with_a_resolvable_kernel_name() {
    resolve_all("q8mv_kernel_for", SHAPES, q8mv_kernel_for);
    resolve_all("mx4pk_kernel_for", SHAPES, mx4pk_kernel_for);
    resolve_all("mxfp4_native_kernel_for", SHAPES, mxfp4_native_kernel_for);
    resolve_all("q2k_kernel_for", SHAPES, q2k_kernel_for);
}

/// The pair lookup, which returns two names at once.
#[test]
fn the_w8a8_expert_pair_lookup_answers_with_resolvable_names() {
    let mut answered = 0usize;
    for &(a, b) in SHAPES {
        let Some((gu, dn)) = w8a8_expert_kernels_for(a, b) else { continue };
        answered += 1;
        for k in [gu, dn] {
            assert!(kernel(k).is_ok(), "w8a8_expert_kernels_for({a}, {b}) answered {k:?}, which kernel() cannot resolve");
        }
    }
    assert!(answered > 0, "w8a8_expert_kernels_for answered no shape at all");
}
