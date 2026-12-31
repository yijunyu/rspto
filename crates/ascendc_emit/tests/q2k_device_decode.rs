//! The Q2_K matvec decodes its blocks ON THE DEVICE, and the emitted kernel is
//! self-consistent.
//!
//! Two different things are pinned here, because the arm has two distinct ways to be
//! wrong and only one of them is visible by reading the emitter:
//!
//! 1. The ARITHMETIC is the one verified elementwise against the CPU reference by
//!    `bench/engine/ascendc/proj_q2k_batched_engine_mc.cpp` (`dot_row_scalar`, mae
//!    4.8e-7 gate/up, 2.8e-7 down). The sub-block index mapping is the part that
//!    looks wrong and is right: plane `p` and group `g` address `qs[32g + e]` and
//!    `qs[16 + 32g + e]` shifted by `2p`, covering activations at `32p + 128g`. A
//!    "simplification" to "sub-block s at qs[16 s]" passes no device check.
//!
//!    Round 390 VECTORISED that decode, and the needles below moved with it. The
//!    mapping did not change -- (p, g, e) was FLATTENED into one lane index,
//!    `lane = 128g + 32p + j`, whose byte is `qs[32g + j]` and whose sub-block is
//!    `lane / 16` -- so what is pinned is now the lane geometry rather than the
//!    scalar spelling of the same arithmetic. Five needles were retired because the
//!    code they named no longer exists in any form:
//!    `">> (2 * __p)"` and `"& 0x03"` (the shift and mask are now `ShiftRight` and
//!    `And` over int32 lanes), `"16 + 32 * __g"` and `"32 + 32 * __g"` (the qs bytes
//!    are staged into a COMPACTED [nsb][64] buffer and indexed `__b * 64`), and
//!    `"32 * __p + 128 * __g"` (the activation run is now the whole 256-element
//!    super-block at `__b * 256`). Measured on ops at the same commit: gate/up mae
//!    5.943396e-07 and down 3.716067e-07 against the f64 oracle, both BETTER than the
//!    scalar arm's 1.704789e-06 / 1.168069e-06 on the same fixtures.
//! 2. Every `bufN` the arm EMITS must also be DECLARED. The emitter derives the
//!    declarations from a hand-maintained per-arm count, and this file's history
//!    records three separate arms that emitted a reference to an undeclared buffer
//!    and were caught only by the device compiler. That check is cheap here.

use ascendc_emit::mlir_to_cpp::convert_mlir_to_cpp;

const UB_910B: usize = 192 * 1024;

/// GLM-5.3-Flash's routed-expert gate/up projection: one 2048-row output, k = 4096.
fn gate_up_mlir() -> &'static str {
    r#"module {
  llvm.func @q2k_gate_up_1x2048_k4096(%w: !llvm.ptr<1>, %x: !llvm.ptr<1>, %y: !llvm.ptr<1>) attributes {hacc.entry} {
    %k = llvm.mlir.constant(4096 : i32) : i32
    %n = llvm.mlir.constant(2048 : i32) : i32
    %z = llvm.mlir.constant(0 : i32) : i32
    %one = llvm.mlir.constant(1 : i32) : i32
    %r = llvm.call @__tile_matvec_q2k_dev_f32(%w, %x, %n, %k) : (!llvm.ptr<1>, !llvm.ptr<1>, i32, i32) -> i32
    %s = llvm.call @__tile_store_at_f32(%y, %r, %z, %one, %n) : (!llvm.ptr<1>, i32, i32, i32, i32) -> i32
    llvm.return
  }
}
"#
}

#[test]
fn the_q2k_arm_decodes_on_device_with_the_verified_index_mapping() {
    let out = convert_mlir_to_cpp(gate_up_mlir(), UB_910B).expect("the q2k device arm must emit");
    let src = &out.source;

    // The raw 84-byte block_q2_K stride: the whole point of the arm is that the
    // weight is NOT expanded to f32 before the kernel sees it.
    assert!(
        src.contains("* 84"),
        "the emitted kernel does not stride the weight by 84 bytes, so it is not \
         reading raw block_q2_K:\n{src}"
    );
    // The per-sub-block scale split, and the 2-bit extraction in its VECTOR form.
    for needle in [
        "& 0x0F",               // dl = d * (sc & 0xF), still a scalar GM read
        ">> 4",                 // ml = dmin * (sc >> 4), likewise
        "AscendC::ShiftRight(", // the plane select, now a vector op
        "(int32_t)(2 * __p)",   // ... by 2p, over int32 lanes
        "AscendC::And(",        // the 2-bit mask, now a vector op
        "[16 * __m]",           // DL/ML run per sub-block: s == lane / 16
        "[128 + 32 * __p]",     // group 1's half of plane p
        "__b * 64]",            // the COMPACTED qs chunk of super-block __b
        "__b * 256]",           // the 256 contiguous activations it covers
    ] {
        assert!(
            src.contains(needle),
            "the emitted kernel is missing {needle}, so its decode is not the one \
             verified against the CPU reference:\n{src}"
        );
    }
    // d and dmin are read as halves at 80 and 82.
    assert!(
        src.contains("__wp + 80"),
        "d/dmin must be read as halves at byte 80 of the block:\n{src}"
    );
}

/// Every buffer the arm references is declared. See the module note (2).
#[test]
fn every_buffer_the_q2k_arm_emits_is_declared() {
    let out = convert_mlir_to_cpp(gate_up_mlir(), UB_910B).expect("the q2k device arm must emit");
    let src = &out.source;

    // Collect every buffer id that appears anywhere in the kernel, then require that
    // each one is also NAMED by the generated prologue that creates it. Guessing the
    // declaration spelling would make the test pass for the wrong reason, so all four
    // shapes the generator uses are accepted.
    let mut used: Vec<u32> = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0usize;
    while let Some(p) = src[i..].find("buf") {
        let s = i + p + 3;
        let mut e = s;
        while e < bytes.len() && bytes[e].is_ascii_digit() {
            e += 1;
        }
        if e > s {
            if let Ok(n) = src[s..e].parse::<u32>() {
                if !used.contains(&n) {
                    used.push(n);
                }
            }
        }
        i = s.max(i + p + 1);
    }
    assert!(!used.is_empty(), "the arm emitted no buffer at all:\n{src}");
    for n in &used {
        let initialised = src.contains(&format!("buf{n}, "))
            || src.contains(&format!("buf{n});"))
            || src.contains(&format!("buf{n} ="))
            || src.contains(&format!("> buf{n}"));
        assert!(
            initialised,
            "buf{n} is referenced but never declared or initialised -- the per-arm \
             buffer count in the analysis pass is short:\n{src}"
        );
    }
}

/// The kernel partitions its rows across cores, and the store follows the partition.
///
/// The two are separate edits in separate arms and must agree. A whole-buffer store
/// beside a partitioned compute loop is correct at blockDim 1 and silently wrong above
/// it, which is why this is pinned here and not left to the device run: substituting
/// the unsliced store into the emitted kernel and replaying it over 48 simulated cores
/// gives max_abs/plane_max = 1.0 (see tools/direct-invoke/host_check_q2k.py).
#[test]
fn the_rows_are_partitioned_across_cores_and_the_store_follows() {
    let out = convert_mlir_to_cpp(gate_up_mlir(), UB_910B).expect("the q2k device arm must emit");
    let src = &out.source;

    for needle in [
        "AscendC::GetBlockNum()",
        "AscendC::GetBlockIdx()",
        // Rounded UP to 8: a DataCopy moves 32-byte blocks, so a band of f32 results
        // narrower than 8 returns exactly that many wrong values.
        "+ 7) / 8 * 8",
    ] {
        assert!(
            src.contains(needle),
            "the emitted kernel is missing `{needle}`, so its rows are not partitioned \
             across cores in the form the store slicing assumes:\n{src}"
        );
    }
    // The bounds must be at PROCESS scope, because the store arm reads them from
    // outside the compute block. Declaring them inside it does not compile, and the
    // only witness of that is the device compiler.
    let lo = src
        .find("int __q2k_lo")
        .expect("the partition bounds must be declared, and named per buffer");
    let block = src
        .find("{ // tile_matvec_q2k_dev")
        .expect("the arm must emit its block");
    assert!(
        lo < block,
        "the partition bounds are declared INSIDE the compute block, but the store \
         arm emits its slice after it and cannot see them:\n{src}"
    );
    // The store must slice on those bounds and must guard the empty range.
    let store = src
        .rfind("AscendC::DataCopy(gm")
        .map(|i| src[i..].to_string())
        .expect("the kernel must store its result");
    assert!(
        store.contains("__q2k_lo"),
        "the store copies the WHOLE buffer beside a partitioned compute loop, so every \
         core writes rows it never computed:\n{store}"
    );
    assert!(
        src.contains("(__q2k_hi") && src.contains(") > (__q2k_lo"),
        "the sliced store is not guarded against an empty range, which a core with no \
         band to compute produces:\n{src}"
    );
}

/// GLM-5.3-Flash's routed-expert down projection: 4096 rows, k = 2048. The other live
/// shape, and the one with nsb = 8 rather than 16.
fn down_mlir() -> &'static str {
    r#"module {
  llvm.func @q2k_down_1x4096_k2048(%w: !llvm.ptr<1>, %x: !llvm.ptr<1>, %y: !llvm.ptr<1>) attributes {hacc.entry} {
    %k = llvm.mlir.constant(2048 : i32) : i32
    %n = llvm.mlir.constant(4096 : i32) : i32
    %z = llvm.mlir.constant(0 : i32) : i32
    %one = llvm.mlir.constant(1 : i32) : i32
    %r = llvm.call @__tile_matvec_q2k_dev_f32(%w, %x, %n, %k) : (!llvm.ptr<1>, !llvm.ptr<1>, i32, i32) -> i32
    %s = llvm.call @__tile_store_at_f32(%y, %r, %z, %one, %n) : (!llvm.ptr<1>, i32, i32, i32, i32) -> i32
    llvm.return
  }
}
"#
}

/// The decode is VECTORISED, and every invariant the device measured is still in force.
///
/// Round 390 replaced the scalar triple loop with a 256-lane decode: the (plane, group,
/// element) triple flattens to LANE = 128g + 32p + j, so one super-block is 256
/// contiguous activations, two 128-lane halves of a plane, and ONE ReduceSum per row.
/// Four separate things can silently un-do that, and each has a device receipt:
///
/// 1. **The And count.** And on dav-2201 is a 16-BIT lane op. And(i32, i32, i32, 64)
///    writes lanes 0..31 and leaves 32..63 at their prior value -- no fault, no warning.
///    That exact kernel ran to completion on ops with **mae 4.004920e+00** against the f64
///    oracle, with the first 128 of 256 lanes correct. The count must be 128 for 64 int32
///    lanes. ShiftRight in the same probe was correct at 64, so this is per-op.
/// 2. **The round-to-8 in the band arithmetic.** Round 389 measured that removing it
///    faults the vector core with rc=507035 at blockDim 3 (band 683) and 48 (band 43).
/// 3. **The partition bounds at Process scope** -- the store arm reads them from outside
///    the compute block, and the only witness of a scoping error is the device compiler.
/// 4. **Whole-32-byte-block DMA.** The strided pull is blockLen 64 = two whole blocks with
///    dstStride 0, which is also why the pad's measured sub-block defect (it replicates
///    element 0 across the destination block) cannot reach this arm.
#[test]
fn the_q2k_decode_is_vectorised_over_256_lanes_with_its_alignment_intact() {
    for (what, mlir) in [("gate/up", gate_up_mlir()), ("down", down_mlir())] {
        let out = convert_mlir_to_cpp(mlir, UB_910B)
            .unwrap_or_else(|e| panic!("the q2k device arm must emit for {what}: {e}"));
        let src = &out.source;

        // (1) The 2-bit mask is applied over 128 SIXTEEN-BIT lanes, not 64 int32 ones.
        let and_at = src
            .find("AscendC::And(")
            .unwrap_or_else(|| panic!("{what}: the mask must be a vector And:\n{src}"));
        let end = src[and_at..]
            .find('\n')
            .map(|e| and_at + e)
            .unwrap_or(src.len());
        let and_line = src[and_at..end].trim_end();
        assert!(
            and_line.ends_with(", 128);"),
            "{what}: the And is called with a count other than 128. It is a 16-bit lane op \
             here, so 64 int32 lanes need count 128; at 64 it writes only half the vector \
             and the emitted kernel measured mae 4.00 on ops:\n{and_line}"
        );

        // (1b) The lane geometry: two 128-lane halves per plane, 256-lane planes, one
        // ReduceSum per row. A regression to per-(p, g) 128-lane work would lose the
        // second half at offset 128 + 32*p.
        for needle in [
            "[128 + 32 * __p]",    // group 1's half of plane p
            "[32 * __p]",          // group 0's half
            ", 256);",             // the 256-lane planes
            "AscendC::ReduceSum(", // ONE reduction per row, not per block
            "[16 * __m]",          // s == lane / 16
        ] {
            assert!(
                src.contains(needle),
                "{what}: the 256-lane form is missing {needle}, so the (p, g, e) triple is \
                 no longer flattened into one lane index:\n{src}"
            );
        }

        // (2) The round-to-8 survives. Round 389 measured rc=507035 without it.
        assert!(
            src.contains("+ 7) / 8 * 8"),
            "{what}: the band arithmetic lost its round-to-8. A band that is not a multiple \
             of 8 f32 FAULTS the vector core with 507035 -- measured at blockDim 3 and 48 in \
             round 389, not merely wrong values:\n{src}"
        );

        // (3) The partition bounds are at Process scope, before the compute block.
        let lo = src
            .find("int __q2k_lo")
            .unwrap_or_else(|| panic!("{what}: the partition bounds must be declared"));
        let block = src
            .find("{ // tile_matvec_q2k_dev")
            .unwrap_or_else(|| panic!("{what}: the arm must emit its block"));
        assert!(
            lo < block,
            "{what}: the partition bounds moved INSIDE the compute block, where the store \
             arm cannot see them:\n{src}"
        );

        // (4) Every DMA this arm adds moves a whole number of 32-byte blocks: the strided
        // qs pull is blockLen 64 with dstStride 0, from the row's qs base at 84*b + 16.
        assert!(
            src.contains("AscendC::DataCopyExtParams __q2kExt{(uint16_t)__nsb, 64, 20, 0, 0}"),
            "{what}: the strided qs pull is not blockLen 64 / srcStride 20 / dstStride 0. \
             blockLen must stay a whole number of 32-byte blocks, and the destination must \
             stay contiguous so each chunk the vector ops read is 32-byte aligned:\n{src}"
        );
        assert!(
            src.contains("* __nsb * 84 + 16]"),
            "{what}: the qs pull does not start at the block qs offset (84*b + 16):\n{src}"
        );

        // The weight GM view must be int8, or DataCopyPad into an int8 tile has no
        // overload and the byte index would be scaled by 4.
        assert!(
            src.contains("SetGlobalBuffer((__gm__ int8_t*)gm0"),
            "{what}: the weight GM tensor is not typed int8, so gm0Tensor[byte] is not a \
             byte index:\n{src}"
        );
    }
}
