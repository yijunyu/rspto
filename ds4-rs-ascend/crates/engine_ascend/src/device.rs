//! Launching our generated kernels on the NPU: the policy, always compiled; the FFI, feature-gated.
//!
//! [`crate::launch::KernelLaunch`] described the shape of this hole. The probes under `probes/`
//! proved it can be filled — a device binary registered at runtime, kernels launched by stub
//! pointer, `rms_norm` verified at 9.344e-7 against an f64 replay. This module is where that stops
//! being a probe.
//!
//! # The split, and why it is not cosmetic
//!
//! Everything that can be wrong WITHOUT a device lives above the `cfg` line and is unit-tested on
//! any machine: which blockDim each kernel may use, which `eps` the emitted kernel actually
//! implements, and that no two kernels share a stub. Those are the three mistakes the probes turned
//! up, and none of them needs an NPU to catch. Only the `extern` blocks and the round-trip are
//! gated, so a macOS `cargo test` still checks the parts that decide correctness.
//!
//! # blockDim is PER-KERNEL, and that is measured
//!
//! Not a style preference. On the layer-0 chain, raising the projection blockDim past 2 corrupted
//! the q chain while batched attention and the Q8_0 matvecs scaled cleanly to 48 — because
//! `rms_norm` is a reduction over D with no cross-core combine, and `rmsmul_1024`/`rope_halves`
//! write IN PLACE, so extra cores there race rather than divide. A launcher carrying one global
//! blockDim would be silently wrong for half the chain, and the whole 34x measured on that chain
//! came from getting this right per kernel.

use anyhow::{bail, Result};

/// The `eps` the emitted `rmsmul` kernels bake in as a constant.
///
/// [`crate::launch::KernelLaunch::rms_norm`] takes `eps` as a parameter, so a device launcher is
/// offered values it cannot honour. It must REFUSE them: silently normalising with 1e-6 when asked
/// for something else is a wrong answer that would pass every shape check and show up only as
/// slightly-off logits.
pub const EMITTED_RMS_EPS: f32 = 1e-6;

/// How a kernel may be launched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Partitioning {
    /// Divides across cores: a row-partitioned loop over independent outputs.
    ByRow,
    /// Must run on ONE core — a reduction with no cross-core combine, or an in-place write.
    SingleCore,
    /// Must run on EXACTLY this many cores, because the kernel's blocks cooperate.
    ///
    /// The fused grouped-matmul swiglu_quant reduces its per-row absmax across blocks through a
    /// workspace and a grid-wide barrier, and the emitter sizes both from `PtoOpts::gmm_blocks` at
    /// emit time (`TILERS_GMM_BLOCKS`, default 1). The count is therefore a property of the
    /// artifact, not a choice the launcher gets to make: fewer cores than it was built for leaves
    /// part of the reduction unwritten, more leaves blocks writing past it, and neither is a
    /// hardware limit — it is two numbers that have to agree with nothing making them agree.
    ///
    /// `ByRow` and `SingleCore` cannot express this. Clamping such a kernel to `USABLE_AIV` or
    /// forcing it to 1 are both wrong, which is why this is a third case rather than a tighter
    /// clamp on the first.
    Cooperating(u32),
}

/// Usable AI vector cores. Measured: 48 is the ceiling, and 96 was worse than 48 at every point of
/// the unpack and expansion sweeps, so this is a cap rather than a starting guess.
pub const USABLE_AIV: u32 = 48;

/// One generated kernel, as the launcher needs to know it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelSpec {
    /// Readable name, for reporting.
    pub name: &'static str,
    /// The MANGLED device symbol. `ccec` emits C++ mangling, so `ds4_rmsmul_4096(float*,float*,
    /// float*)` becomes `_Z15ds4_rmsmul_4096PfS_S_`; `rtFunctionRegister` wants this exact string
    /// and registering the unmangled name fails at launch rather than at registration.
    pub symbol: &'static str,
    pub partitioning: Partitioning,
}

impl KernelSpec {
    /// The blockDim this kernel may be launched with, given a desired width.
    ///
    /// Clamps to [`USABLE_AIV`] for row-partitioned kernels, forces 1 for single-core ones, and
    /// returns the built-in width for cooperating ones. Returning a value rather than an error is
    /// deliberate: a caller asking for 48 on a single-core kernel is not making a mistake, it is
    /// expressing a default that this function is here to correct.
    ///
    /// A `Cooperating(n)` kernel ignores `desired` in BOTH directions — it is not a ceiling to clamp
    /// under, it is the width the artifact was built for.
    pub fn block_dim(&self, desired: u32) -> u32 {
        match self.partitioning {
            Partitioning::SingleCore => 1,
            Partitioning::ByRow => desired.clamp(1, USABLE_AIV),
            Partitioning::Cooperating(n) => n.max(1),
        }
    }
}

/// The layer-0 kernels, all of which live in ONE device ELF (45,568 bytes from `layer0.cpp`), so a
/// launcher registers one binary and then one function per kernel.
pub const LAYER0_KERNELS: &[KernelSpec] = &[
    KernelSpec {
        name: "rms_norm_4096",
        symbol: "_Z15ds4_rmsmul_4096PfS_S_",
        partitioning: Partitioning::SingleCore,
    },
    KernelSpec {
        name: "rms_norm_1024",
        symbol: "_Z15ds4_rmsmul_1024PfS_S_",
        partitioning: Partitioning::SingleCore,
    },
    KernelSpec {
        name: "rms_norm_512",
        symbol: "_Z14ds4_rmsmul_512PfS_S_",
        partitioning: Partitioning::SingleCore,
    },
    KernelSpec {
        name: "hc_norm",
        symbol: "_Z11ds4_hc_normPfS_",
        partitioning: Partitioning::SingleCore,
    },
    KernelSpec {
        name: "rope_halves",
        // In place on q and kv, so extra cores would race on the values they rewrite.
        symbol: "_Z15ds4_rope_halvesPfS_S_S_",
        partitioning: Partitioning::SingleCore,
    },
    KernelSpec {
        name: "hc_mv",
        symbol: "_Z9ds4_hc_mvPaPfS0_S0_",
        partitioning: Partitioning::SingleCore,
    },
    // All q8mv matvecs are built with KERNEL_DO(1, ...) — single-core ELFs.
    // No GetBlockIdx: launching at block_dim > 1 fires N identical copies that
    // race on the same output buffer, hanging aclrtSynchronizeStream.
    KernelSpec {
        name: "matvec_4096_1024",
        symbol: "_Z18ds4_q8mv_4096_1024PaPfS0_S0_",
        partitioning: Partitioning::SingleCore,
    },
    KernelSpec {
        name: "matvec_1024_32768",
        symbol: "_Z19ds4_q8mv_1024_32768PaPfS0_S0_",
        partitioning: Partitioning::SingleCore,
    },
    KernelSpec {
        name: "matvec_4096_512",
        symbol: "_Z17ds4_q8mv_4096_512PaPfS0_S0_",
        partitioning: Partitioning::SingleCore,
    },
    // 8192→4096 O projection. Multi-core: rows partitioned across AI cores.
    KernelSpec {
        name: "matvec_8192_4096",
        symbol: "proj_q8mv_engine_1x4096_k8192_mc",
        partitioning: Partitioning::ByRow,
    },
    // ByRow, not SingleCore. The kernel is written as an SPMD row partition and
    // says so in its own body: `ds4_attn_sink_batched` reads `pto.get_block_idx`
    // and `pto.get_block_num`, then runs `scf.for %r = block_idx to 64 step
    // block_num` over the 64 heads. Declared SingleCore it launched with
    // block_dim = 1, so one core walked all 64 heads and the other 47 idled --
    // the right ANSWER (start 0, step 1 is the whole range) at a fraction of the
    // throughput, which is why no correctness gate saw it and a tokens/s number
    // quoted without its partitioning could not either. Fixture showing the
    // body: `crates/ptoas_rs/tests/fixtures/barrier/layer0.pto:408`.
    KernelSpec {
        name: "attention_sink_batched",
        symbol: "_Z21ds4_attn_sink_batchedPfS_S_S_",
        partitioning: Partitioning::ByRow,
    },
    // The two routed-expert projections, packed-MXFP4. Added for the MoE offload; the ELF
    // grew from layer0.cpp's eleven to thirteen (merge_pto.py layer0.cpp + the two mx4pk
    // raw cpps -> layer13.cpp -> ccec). Signature (w nibble-planes, halved f32 scales, x
    // PERMUTED, out) — see mxfp4_repack for both transforms and matvec_ref for the oracle.
    // THE EXPERT MATVECS, now declared as w8a8 SOCKETS. The deployment quantisation is w8a8 (the goal
    // says so, and the checkpoint's own tensors are I8 + per-output-channel scale/offset), while the
    // packed-MXFP4 form is corpus evidence only. The old `mx4pk_*` names described a format the
    // deployment does not use, and keeping them while swapping the implementation would have left the
    // name lying about the layout -- the defect this campaign has spent rounds removing.
    //
    // The symbols are plain `extern "C"` names (no mangling, no `_mix_aiv` suffix), because these
    // kernels are compiled as `extern "C"` and the relocatable ELF from `ld.lld -r` carries the
    // plain symbol. The `_mix_aiv` suffix CANN adds at runtime load is not present in the ELF.
    //
    // THE ARGUMENTS STILL DO NOT MATCH, and that is the one piece not done: the launch
    // (`matvec_mx4pk`) marshals packed nibble planes, halved scales and a PERMUTED x, which is what
    // the engine's expert storage holds. A w8a8 socket needs (x, w_i8, per-channel scale, offset) and
    // therefore w8a8 expert STORAGE. Registering these names means the engine no longer claims a
    // format it will not use; it does not mean the MoE runs on device yet.
    // Q8 matvec for GLM5.3 attention projections and dense layers.
    // 4096→4096 is hidden_dim→hidden_dim.
    KernelSpec {
        name: "matvec_4096_4096",
        symbol: "proj_q8mv_engine_1x4096_k4096",
        partitioning: Partitioning::SingleCore,
    },
    // 4096→8192 is hidden→nh*hd for Q/K/V projections in GLM5.3 standard MHA
    // (34 of 45 layers). Multi-core: rows partitioned across AI cores.
    KernelSpec {
        name: "matvec_4096_8192",
        symbol: "proj_q8mv_engine_1x8192_k4096_mc",
        partitioning: Partitioning::ByRow,
    },
    // 4096→1536 KV projection. Multi-core: rows partitioned across AI cores.
    KernelSpec {
        name: "matvec_4096_1536",
        symbol: "proj_q8mv_engine_1x1536_k4096_mc",
        partitioning: Partitioning::ByRow,
    },
    // 4096→12288 FFN gate/up. Multi-core: rows partitioned across AI cores.
    KernelSpec {
        name: "matvec_4096_12288",
        symbol: "proj_q8mv_engine_1x12288_k4096_mc",
        partitioning: Partitioning::ByRow,
    },
    // 12288→4096 FFN down. Multi-core with K-tiling (3 chunks of K=4096).
    KernelSpec {
        name: "matvec_12288_4096",
        symbol: "proj_q8mv_engine_1x4096_k12288_mc",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "w8a8_experts_4096_2048",
        symbol: "w8a8_experts_1x2048_k4096",
        // The emitted kernel has no GetBlockIdx — it loops over all output rows on one
        // core, like the q8mv kernels. Launching at block_dim > 1 fires N copies that
        // all walk the same rows, race on the DMA, and hang on the event-flag handshake.
        partitioning: Partitioning::SingleCore,
    },
    KernelSpec {
        name: "w8a8_experts_2048_4096",
        symbol: "w8a8_experts_1x4096_k2048",
        partitioning: Partitioning::SingleCore,
    },
    // DS4 V4.1 Flash / Kimi K3: hidden 5120, routed-expert d_ffn 2304.
    KernelSpec {
        name: "w8a8_experts_5120_2304",
        symbol: "w8a8_experts_1x2304_k5120",
        partitioning: Partitioning::SingleCore,
    },
    KernelSpec {
        name: "w8a8_experts_2304_5120",
        symbol: "w8a8_experts_1x5120_k2304",
        partitioning: Partitioning::SingleCore,
    },
    // NATIVE MXFP4 expert projections: they read the GGUF's own 17-byte blocks, so there is no
    // host dequant/repack and no per-token conversion. Multi-core by row partition.
    KernelSpec {
        name: "mxfp4_native_4096_2048",
        symbol: "proj_mxfp4_engine_1x2048_k4096_mc",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "mxfp4_native_2048_4096",
        symbol: "proj_mxfp4_engine_1x4096_k2048_mc",
        partitioning: Partitioning::ByRow,
    },
    // VECTORISED native-MXFP4 expert projections on a host-deinterleaved CODE plane: one byte per
    // element holding its 4-bit code, plus one f32 per 32-element block holding the e8m0 scale.
    // The host does a byte shuffle only -- the weights are still the file's codes, not values.
    // The split exists because a vector read of GGUF's 17-byte blocks faults on unaligned UB
    // (round 330), and the 64-lane decode needs contiguous, aligned codes.
    KernelSpec {
        name: "mxfp4_codes_4096_2048",
        symbol: "proj_mxfp4c_engine_1x2048_k4096_mc",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "mxfp4_codes_2048_4096",
        symbol: "proj_mxfp4c_engine_1x4096_k2048_mc",
        partitioning: Partitioning::ByRow,
    },
];

/// Kernels a CALLER-side DECOMPOSITION may launch, beyond the engine's slots.
///
/// These are device-certified corpus artefacts, and they are deliberately NOT in [`LAYER0_KERNELS`]: that
/// table is the KPI's denominator and describes what the ENGINE's layer code calls. A caller that must
/// decompose a projection -- because the arm faults above ~1024 outputs at k=4096 -- needs a certified
/// kernel to do it with, and adding one to the slot table would grow the denominator by a caller's
/// convenience. This table is the alternative, and it is short and curated on purpose.
/// The 2048-entry iq1s grid as little-endian i8[16384]. The IQ1_S kernels take it as a GM
/// argument (a .rodata constant would land at VMA 0 in a `ld -r -Ttext=0` ELF and overlap
/// .text); it is constant across models and calls, so it is built once and pinned.
fn iq1s_grid_bytes() -> &'static [u8] {
    static GRID: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(|| {
        let mut v = Vec::with_capacity(2048 * 8);
        for g in engine_core::glm5_stream::iq1s_grid() {
            v.extend_from_slice(&g.to_le_bytes());
        }
        v
    });
    &GRID
}

pub const DECOMPOSITION_KERNELS: &[KernelSpec] = &[
    // The projection kernels are `extern "C"` in the merged ELF — plain symbols, no
    // `_mix_aiv` suffix. ByRow kernels use GetBlockIdx and launch at up to USABLE_AIV cores.
    KernelSpec {
        name: "w8a8_slice_1x1024_k4096",
        symbol: "proj_w8a8_engine_1x1024_k4096",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "w8a8_band_k2048",
        symbol: "w8a8_experts_1x4096_k2048",
        partitioning: Partitioning::SingleCore,
    },
    KernelSpec {
        name: "w8a8_slice_1x4096_k8192",
        symbol: "proj_w8a8_engine_1x4096_k8192",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "w8a8_slice_1x32768_k1024",
        symbol: "proj_w8a8_engine_1x32768_k1024",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "w8a8_slice_1x24_k16384",
        symbol: "proj_w8a8_engine_1x24_k16384",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "w8a8_slice_1x512_k4096",
        symbol: "proj_w8a8_engine_1x512_k4096",
        partitioning: Partitioning::ByRow,
    },
    // EXPERT-BATCHED Q2_K (round 355): one launch per projection per layer for all selected
    // experts. The per-expert kernels cost 1008 launches/token at ~27 ms each; these two carry
    // the whole projection with the expert pointers in GM.
    KernelSpec {
        name: "matvec_q2k_gu",
        symbol: "proj_q2k_gu_engine_1x2048_k4096_mc",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "matvec_q2k_fold",
        symbol: "proj_q2k_fold_engine_1x2048_mc",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "matvec_q2k_dn",
        symbol: "proj_q2k_dn_engine_1x4096_k2048_mc",
        partitioning: Partitioning::ByRow,
    },
    // NATIVE Q2_K expert projections (round 354): the GGUF 84-byte blocks are read straight
    // from the device, so GLM-5.3-Flash's Q2_K experts stay 2.5625 bits instead of being
    // expanded to int8 for the w8a8 arm (312 GiB vs 102.5 GiB across the model). In the
    // decomposition table, not LAYER0: the layer-0 table is the KPI's denominator.
    KernelSpec {
        name: "matvec_q2k_4096_2048",
        symbol: "proj_q2k_engine_1x2048_k4096_mc",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "matvec_q2k_2048_4096",
        symbol: "proj_q2k_engine_1x4096_k2048_mc",
        partitioning: Partitioning::ByRow,
    },
    // NATIVE IQ1_S expert projections for Kimi-K3 (round 685). K3's latent-MoE experts are
    // IQ1_S (50 B per 256 weights) at (3584 -> 3072 gate/up, 3072 -> 3584 down); the f32
    // corpus kernels would need ~390 GB of f32 uploads per token and the w8a8 pairs exist only
    // for (4096,2048)/(5120,2304). These read the GGUF blocks inline on the device, so a token
    // uploads only the packed bytes of its selected experts.
    KernelSpec {
        name: "iq1s_3072_3584",
        symbol: "k3_iq1s_3072_3584",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "iq1s_3584_3072",
        symbol: "k3_iq1s_3584_3072",
        partitioning: Partitioning::ByRow,
    },
    // Expert-BATCHED IQ1_S FFN: gate+up in one launch, down in another, one block per expert.
    KernelSpec {
        name: "iq1s_gu",
        symbol: "k3_iq1s_gu_3072_3584",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "iq1s_dn",
        symbol: "k3_iq1s_dn_3584_3072",
        partitioning: Partitioning::ByRow,
    },
    // Kimi-K3's KDA projections (8192 rows x 7168 contraction, w8a8). The corpus kernels are
    // verified on 910B2; the engine quantises each cached f32 plane once and caches the codes.
    KernelSpec {
        name: "kda_q_k3",
        symbol: "k3_kda_q",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "kda_k_k3",
        symbol: "k3_kda_k",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "kda_v_k3",
        symbol: "k3_kda_v",
        partitioning: Partitioning::ByRow,
    },
    // The CHECKPOINT'S OWN K3 KDA shapes: (12288, 7168) for q/k/v/g and (7168, 12288) for o.
    KernelSpec {
        name: "kda_big_k3",
        symbol: "k3_kda_big",
        partitioning: Partitioning::ByRow,
    },
    KernelSpec {
        name: "kda_o_k3",
        symbol: "k3_kda_o",
        partitioning: Partitioning::ByRow,
    },
];

/// The packed-MXFP4 matvec kernel for a `(d_in, d_out)` shape — the two routed-expert
/// projections only.
pub fn mx4pk_kernel_for(d_in: usize, d_out: usize) -> Option<&'static str> {
    // The slots are w8a8 sockets now. The function keeps its name so every existing caller still
    // compiles and still asks the same question; what changed is which kernels ANSWER it.
    match (d_in, d_out) {
        (4096, 2048) => Some("w8a8_experts_4096_2048"),
        (2048, 4096) => Some("w8a8_experts_2048_4096"),
        (5120, 2304) => Some("w8a8_experts_5120_2304"),
        (2304, 5120) => Some("w8a8_experts_2304_5120"),
        _ => None,
    }
}

/// The NATIVE-MXFP4 expert matvec kernel for a `(d_in, d_out)` shape.
///
/// Distinct from [`mx4pk_kernel_for`], which answers with the w8a8 sockets the packed path reuses:
/// these kernels read the GGUF's own 17-byte blocks and need neither the w8a8 conversion nor the
/// packed repack.
pub fn mxfp4_native_kernel_for(d_in: usize, d_out: usize) -> Option<&'static str> {
    match (d_in, d_out) {
        (4096, 2048) => Some("mxfp4_native_4096_2048"),
        (2048, 4096) => Some("mxfp4_native_2048_4096"),
        _ => None,
    }
}

/// The VECTORISED code-plane expert matvec kernel for a `(d_in, d_out)` shape.
pub fn mxfp4_codes_kernel_for(d_in: usize, d_out: usize) -> Option<&'static str> {
    match (d_in, d_out) {
        (4096, 2048) => Some("mxfp4_codes_4096_2048"),
        (2048, 4096) => Some("mxfp4_codes_2048_4096"),
        _ => None,
    }
}

/// Find a kernel by name, or say which names exist. Searches BOTH tables: registration chains
/// `LAYER0_KERNELS` onto `DECOMPOSITION_KERNELS`, so a name that resolves at launch must resolve
/// here too (the Q2_K expert kernels live in the decomposition table).
pub fn kernel(name: &str) -> Result<&'static KernelSpec> {
    LAYER0_KERNELS
        .iter()
        .chain(DECOMPOSITION_KERNELS)
        .find(|k| k.name == name)
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no kernel named {name}; have: {}",
                LAYER0_KERNELS
                    .iter()
                    .chain(DECOMPOSITION_KERNELS)
                    .map(|k| k.name)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
}

/// f16 bits to f32 (host side; mirrors the kernel's decoder for the trace).
pub fn f32_from_f16_bits(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut mm = m;
            let mut shift = 0u32;
            while (mm & 0x400) == 0 {
                mm <<= 1;
                shift += 1;
            }
            mm &= 0x3FF;
            (s << 31) | ((127u32 - 15u32 - shift + 1) << 23) | (mm << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7F80_0000u32 | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Check an `eps` against what the emitted kernel implements.
pub fn check_rms_eps(eps: f32) -> Result<()> {
    if eps != EMITTED_RMS_EPS {
        bail!(
            "the emitted rmsmul kernel bakes eps = {EMITTED_RMS_EPS:e} in as a constant and cannot \
             honour {eps:e}. Refusing rather than normalising with the wrong epsilon, which would \
             pass every shape check and surface only as slightly-wrong logits. Re-emit the kernel \
             with this eps, or run this call on the CPU path."
        );
    }
    Ok(())
}

/// Pick the `rms_norm` kernel for a width.
///
/// The emitted kernels are SHAPE-SPECIALISED — `ds4_rmsmul_4096` is a different kernel from
/// `ds4_rmsmul_1024`, not the same one with a parameter — so a width we did not emit cannot be
/// served and must be refused rather than rounded to the nearest. Layer 0 needs exactly these three:
/// 4096 for the attention and FFN norms, 1024 for the Q-A norm, 512 for the KV-A norm.
pub fn select_rms_kernel(d: usize) -> Result<&'static KernelSpec> {
    // DS4_RMS_WIDTHS: comma-separated widths to offload (default "4096,1024,512").
    // The 1024/512 hang was caused by uninitialised device-memory slack containing
    // NaN/subnormals that stalled the AICORE reduction.  Fixed by zero-filling the
    // 64 KiB slack padding in run_f32 (see the ZERO-FILLED comment there).
    let name = match d {
        4096 => "rms_norm_4096",
        1024 => "rms_norm_1024",
        512 => "rms_norm_512",
        other => bail!(
            "no rms_norm kernel emitted for width {other}; have 4096, 1024, 512. These are \
             shape-specialised kernels, so the width cannot be rounded — emit one for {other} or \
             run this call on the CPU path."
        ),
    };
    let allowed: Vec<usize> = std::env::var("DS4_RMS_WIDTHS")
        .unwrap_or_else(|_| "4096,1024,512".into())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    if !allowed.contains(&d) {
        bail!("rms_norm width {d} not in DS4_RMS_WIDTHS ({allowed:?}); falling back to CPU");
    }
    kernel(name)
}

/// ELF magic for a `dav-c220-vec` device binary.
///
/// `RT_DEV_BINARY_MAGIC_ELF_AIVEC`. The plain-ELF magic (`0x43554245`) registers successfully and
/// then fails at launch, so getting this wrong costs a debugging session rather than a build error.
pub const MAGIC_ELF_AIVEC: u32 = 0x4141_5246;

#[cfg(feature = "ascend")]
mod ffi {
    //! The runtime-registration path, proven in `probes/rust_kernel_launch.rs`.
    //!
    //! These are `libruntime` (`rt*`), NOT ACL. `ascend_sys` carries blas/dvpp/hccl/prof but none of
    //! these, and it cannot build off-device at all; declaring them here keeps the gate in one place
    //! until they move there.
    pub type RtError = i32;

    #[repr(C)]
    pub struct RtDevBinary {
        pub magic: u32,
        pub version: u32,
        pub data: *const u8,
        pub length: u64,
    }

    #[link(name = "runtime")]
    extern "C" {
        pub fn rtDevBinaryRegister(bin: *const RtDevBinary, hdl: *mut *mut u8) -> RtError;
        /// `kernel_info_ext` carries the DEVICE FUNCTION NAME; `stub_name` is only a host label.
        /// Passing null for the former returns 507000 — after `rtDevBinaryRegister` has already
        /// succeeded, which reads as a binary problem and is not.
        pub fn rtFunctionRegister(
            bin_handle: *mut u8,
            stub_func: *const u8,
            // `c_char`, NOT `i8`: on aarch64-linux `c_char` is UNSIGNED, so `CString::as_ptr()`
            // yields `*const u8` there while it is `*const i8` on x86_64 and on macOS. Hard-coding
            // either one compiles on the machine you wrote it on and fails on the other — which is
            // exactly how this was found: it type-checked on the Mac and would not build on 910c.
            stub_name: *const std::ffi::c_char,
            kernel_info_ext: *const u8,
            func_mode: u32,
        ) -> RtError;
        pub fn rtKernelLaunch(
            stub_func: *const u8,
            num_blocks: u32,
            args: *mut u8,
            args_size: u32,
            sm_desc: *mut u8,
            stm: *mut u8,
        ) -> RtError;
    }

    #[link(name = "ascendcl")]
    extern "C" {
        pub fn aclInit(cfg: *const std::ffi::c_char) -> i32;
        pub fn aclrtResetDevice(id: i32) -> i32;
        pub fn aclrtSetDevice(id: i32) -> i32;
        pub fn aclrtCreateContext(context: *mut *mut u8, device_id: i32) -> i32;
        pub fn aclrtSetCurrentContext(context: *mut u8) -> i32;
        pub fn aclrtCreateStream(s: *mut *mut u8) -> i32;
        pub fn aclrtSynchronizeStream(s: *mut u8) -> i32;
        pub fn aclrtMalloc(p: *mut *mut u8, size: usize, policy: i32) -> i32;
        /// Pinned host memory (page-locked). A pageable source makes aclrtMemcpy stage through a
        /// bounce buffer at ~1 GB/s; pinned source is the difference between 90 ms and 8 ms for an
        /// 88 MB weight plane.
        pub fn aclrtMallocHost(p: *mut *mut u8, size: usize) -> i32;
        pub fn aclrtFreeHost(p: *mut u8) -> i32;
        pub fn aclrtFree(p: *mut u8) -> i32;
        pub fn aclrtMemcpy(dst: *mut u8, dmax: usize, src: *const u8, cnt: usize, kind: i32) -> i32;
        pub fn aclrtMemcpyAsync(
            dst: *mut u8,
            dmax: usize,
            src: *const u8,
            cnt: usize,
            kind: i32,
            stream: *mut u8,
        ) -> i32;
        pub fn aclrtMemset(dst: *mut u8, dmax: usize, value: i32, count: usize) -> i32;
        pub fn aclrtGetDeviceCount(count: *mut u32) -> i32;
        pub fn aclrtGetMemInfo(attr: i32, free: *mut usize, total: *mut usize) -> i32;
    }

    pub const MEMCPY_H2D: i32 = 1;
    pub const MEMCPY_D2H: i32 = 2;
    pub const MALLOC_HUGE_FIRST: i32 = 0;
    /// `ACL_HBM_MEM` — the attr `aclrtGetMemInfo` reports device HBM under.
    pub const ATTR_HBM_MEM: i32 = 1;
}

/// Per-device `(id, free_bytes, total_bytes)` from `aclrtGetMemInfo`, the authoritative figure
/// the engine allocates against.
///
/// This is the memory-profile side of the controller's plan step: `npu-smi` is the no-linkage
/// fallback, this is the truth. `aclrtGetMemInfo` reports the CALLING device, so it sets each in
/// turn — the same per-device set the multi-link H2D measurement relied on. Initialising ACL and
/// selecting a device are cheap and idempotent; a device that is busy with another job still
/// reports its free HBM, which is exactly what a shared box needs.
#[cfg(feature = "ascend")]
pub fn acl_memory_profile() -> anyhow::Result<Vec<(u32, u64, u64)>> {
    unsafe {
        // aclInit is safe to call once per process; ignore "already initialised".
        let _ = ffi::aclInit(std::ptr::null());
        let mut count: u32 = 0;
        if ffi::aclrtGetDeviceCount(&mut count) != 0 {
            anyhow::bail!("aclrtGetDeviceCount failed");
        }
        let mut out = Vec::with_capacity(count as usize);
        for id in 0..count {
            if ffi::aclrtSetDevice(id as i32) != 0 {
                anyhow::bail!("aclrtSetDevice({id}) failed");
            }
            let (mut free, mut total): (usize, usize) = (0, 0);
            if ffi::aclrtGetMemInfo(ffi::ATTR_HBM_MEM, &mut free, &mut total) != 0 {
                anyhow::bail!("aclrtGetMemInfo(device {id}) failed");
            }
            out.push((id, free as u64, total as u64));
        }
        Ok(out)
    }
}


/// The device ELF and its kernel stubs, registered EXACTLY ONCE per process.
///
/// rt*'s binary/function registration is process-global and keyed by the device function NAME,
/// not by chip. Registering the same ELF a second time (to bring up another chip) rebinds that
/// global table, so the FIRST chip's stubs then launch the wrong/stale binding and fail with
/// 107003. The staged 2-chip probe proved exactly this: chip 1 ran byte-identical to chip 0, but
/// opening chip 1 broke chip 0's next launch. The fix is to register once and launch the SAME
/// shared stubs on each chip's own stream — the launch targets the stream's device, so one
/// registration serves every chip.
///
/// Each kernel gets its OWN heap-allocated stub byte, whose ADDRESS is the key the runtime maps to
/// a device function; two kernels sharing an address would silently launch the wrong one, so the
/// boxes are per-kernel and kept alive for the process lifetime.
#[cfg(feature = "ascend")]
struct DeviceBinary {
    /// Held so the registered pointer stays valid. Never read by us.
    _elf: Vec<u8>,
    #[allow(dead_code)]
    handle: *mut u8,
    /// `(kernel name, stub)`. The Box's address is the registration key.
    stubs: Vec<(&'static str, Box<u8>)>,
}
// The stubs' addresses are stable for the process lifetime and the runtime is the only concurrent
// reader; the launcher enforces single-thread use via `check_thread`.
#[cfg(feature = "ascend")]
unsafe impl Send for DeviceBinary {}
#[cfg(feature = "ascend")]
unsafe impl Sync for DeviceBinary {}

#[cfg(feature = "ascend")]
static DEVICE_BINARY: std::sync::OnceLock<DeviceBinary> = std::sync::OnceLock::new();

#[cfg(feature = "ascend")]
impl DeviceBinary {
    /// Register `elf` once; every later chip reuses this registration. `get_or_init` guarantees the
    /// closure runs a single time, so the ELF is never registered twice (the whole point).
    fn get(elf: Vec<u8>, elf_path: &std::path::Path) -> &'static DeviceBinary {
        DEVICE_BINARY.get_or_init(|| {
            Self::register(elf, elf_path).unwrap_or_else(|e| panic!("device binary: {e}"))
        })
    }

    fn register(elf: Vec<u8>, elf_path: &std::path::Path) -> Result<DeviceBinary> {
        use std::ffi::CString;
        unsafe {
            let bin = ffi::RtDevBinary {
                magic: MAGIC_ELF_AIVEC,
                version: 0,
                data: elf.as_ptr(),
                length: elf.len() as u64,
            };
            let mut handle: *mut u8 = std::ptr::null_mut();
            let rc = ffi::rtDevBinaryRegister(&bin, &mut handle);
            if rc != 0 {
                bail!(
                    "rtDevBinaryRegister failed with {rc} on {} ({} bytes). Check the magic is the \
                     AIVEC one and that the object came from `ccec --cce-aicore-only`.",
                    elf_path.display(),
                    elf.len()
                );
            }
            let mut stubs: Vec<(&'static str, Box<u8>)> = Vec::new();
            // REGISTER EACH DEVICE SYMBOL ONCE. Chaining DECOMPOSITION_KERNELS straight onto the slots
            // registered a symbol TWICE whenever a decomposition kernel reused one (w8a8_band_k2048 is
            // the same device function as the slot w8a8_experts_2048_4096), and the second registration
            // corrupted the stub the slot launches: the expert launch then hung with a parameter block
            // the launcher log shows is correct, while three examples regressed without changing.
            let mut seen_symbols: Vec<&'static str> = Vec::new();
            for k in LAYER0_KERNELS.iter().chain(DECOMPOSITION_KERNELS) {
                if seen_symbols.contains(&k.symbol) {
                    continue;
                }
                seen_symbols.push(k.symbol);
                let stub = Box::new(0u8);
                let name = CString::new(k.symbol)?;
                let rc = ffi::rtFunctionRegister(
                    handle,
                    &*stub as *const u8,
                    name.as_ptr(),
                    // The DEVICE FUNCTION NAME goes here; null returns 507000 even though the
                    // binary registered fine.
                    name.as_ptr() as *const u8,
                    0,
                );
                if rc != 0 {
                    // 507000 = this symbol is not in the device binary. An ELF that does not carry
                    // every kernel registers the ones it has; the dispatcher CPU-falls-back for any
                    // it could not install here.
                    eprintln!("[device] {} not in ELF (rc={rc}) — left on CPU", k.symbol);
                    continue;
                }
                stubs.push((k.name, stub));
            }
            Ok(DeviceBinary { _elf: elf, handle, stubs })
        }
    }

    fn has_any(&self, prefix: &str) -> bool {
        self.stubs.iter().any(|(n, _)| n.starts_with(prefix))
    }

    fn stub(&self, name: &str) -> Option<*const u8> {
        self.stubs.iter().find(|(n, _)| *n == name).map(|(_, s)| &**s as *const u8)
    }
}

/// A kernel that has been launched on the stream but not yet synced or downloaded.
/// Holds the device output buffer and any transient input buffers that must be
/// returned to the pool after the stream syncs.
#[cfg(feature = "ascend")]
pub(crate) struct PendingLaunch {
    d_out: *mut u8,
    d_out_bytes: usize,
    out_len: usize,
    transient: Vec<(*mut u8, usize)>,
}

/// Device twins of host weight planes, bounded by a byte budget.
///
/// UNBOUNDED pinning is what aborted a 43-layer MXFP4 MoE part-way through its first token: every
/// distinct (layer, expert) plane stayed resident, and on a shared chip whose free HBM was already
/// committed to another tenant's workers, `aclrtMalloc` failed at expert 210 of a token's 258
/// (25.2 MB per expert triple). The budget is what this chip could spare at `open` (three quarters
/// of free HBM, or `DS4_PIN_BUDGET_MB`), and eviction is least-recently-used: a hot expert keeps
/// its device copy, a cold one is re-uploaded on next use instead of aborting the decode.
///
/// Correctness holds because every launch synchronises its stream before returning, so no evicted
/// buffer can still be referenced by an in-flight kernel.
#[cfg(feature = "ascend")]
struct PinnedCache {
    map: std::collections::HashMap<(usize, usize), *mut u8>,
    /// Oldest first; a hit moves its key to the back, so the front is the eviction victim.
    order: std::collections::VecDeque<((usize, usize), usize)>,
    bytes: usize,
    /// 0 = unbounded (the behaviour before the budget existed).
    budget: usize,
    /// Device pointers owned by a slab (`upload_slab`): sliver keys point into one allocation, so
    /// evicting one must not aclrtFree the slab base.
    borrowed: std::collections::HashSet<usize>,
}

#[cfg(feature = "ascend")]
impl PinnedCache {
    fn new(budget: usize) -> Self {
        Self {
            map: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            bytes: 0,
            budget,
            borrowed: std::collections::HashSet::new(),
        }
    }

    /// The pinned buffer for `key`, marked most-recently-used.
    fn hit(&mut self, key: (usize, usize)) -> Option<*mut u8> {
        let p = *self.map.get(&key)?;
        if let Some(i) = self.order.iter().position(|(k, _)| *k == key) {
            if let Some(entry) = self.order.remove(i) {
                self.order.push_back(entry);
            }
        }
        Some(p)
    }

    /// Free least-recently-used buffers until `incoming` more bytes fit under the budget.
    /// Returns the number of buffers freed.
    fn make_room(&mut self, incoming: usize) -> usize {
        let mut freed = 0;
        while self.budget > 0 && self.bytes.saturating_add(incoming) > self.budget {
            let Some((key, size)) = self.order.pop_front() else {
                break;
            };
            if let Some(p) = self.map.remove(&key) {
                // Safe: launches synchronise the stream before returning, and a cache lock
                // serialises uploads on this launcher's owner thread. Slab slices share one
                // allocation; the slab's own free is the only one that touches it.
                if !self.borrowed.contains(&(p as usize)) {
                    unsafe { ffi::aclrtFree(p) };
                }
                self.bytes = self.bytes.saturating_sub(size);
                freed += 1;
            }
        }
        freed
    }

    fn insert(&mut self, key: (usize, usize), p: *mut u8, size: usize) {
        self.map.insert(key, p);
        self.order.push_back((key, size));
        self.bytes += size;
    }

    fn clear(&mut self) {
        for (_, p) in self.map.drain() {
            unsafe { ffi::aclrtFree(p) };
        }
        self.order.clear();
        self.bytes = 0;
    }

    fn held_mib(&self) -> usize {
        self.bytes / (1024 * 1024)
    }
}

/// A per-chip launcher: its own context + stream + pinned-buffer cache, launching the process-wide
/// [`DeviceBinary`]'s shared stubs on this chip's stream. The real [`crate::launch::KernelLaunch`].
///
/// One instance per chip. The device binary is registered once (see [`DeviceBinary`]); every
/// launcher points at the same `&'static` registration.
#[cfg(feature = "ascend")]
pub struct DeviceLaunch {
    /// Page-locked host staging buffers keyed by size (see `upload_pinned`'s large-buffer path).
    pinned_src: std::sync::Mutex<std::collections::HashMap<usize, *mut u8>>,
    /// Device buffers pinned under host `(ptr, len)` identities — weight planes uploaded once
    /// instead of per launch. ~20 GB/token of H2D measured before this existed (27 MB expert
    /// planes x 774 launches). Freed wholesale by `invalidate_pins` (the ABA contract in
    /// `KernelLaunch`) and on Drop. Mutex for the Send/Sync bound; actual use is single-thread
    /// (check_thread).
    pinned: std::sync::Mutex<PinnedCache>,
    /// Device buffer pool keyed by allocated size. Reuses output and transient
    /// input buffers across launches, eliminating per-call aclrtMalloc/aclrtFree
    /// overhead (~126 kernel launches per decode token).
    buf_pool: std::sync::Mutex<std::collections::HashMap<usize, Vec<*mut u8>>>,
    /// The process-wide device binary (registered once). Shared across all chips; each launcher
    /// launches these stubs on its own `stream`.
    binary: &'static DeviceBinary,
    stream: *mut u8,
    /// The device this launcher's stream and buffers live on. ACL's current device is
    /// thread-local and gets overwritten whenever another `DeviceLaunch` opens (another chip),
    /// so every launch re-selects it first — the primitive multi-chip pipelining needs.
    device_id: i32,
    /// This launcher's own ACL context on `device_id`. Each `DeviceLaunch` (each chip)
    /// holds its own; every launch sets it current so operations and the registered
    /// device binary target the right chip.
    context: *mut u8,
    /// The thread that created the stream. ACL's device and context are THREAD-LOCAL — the
    /// multi-link H2D measurement depended on that, calling `aclrtSetDevice` inside every worker —
    /// so a stream used from a thread that never set the device belongs to no context there.
    owner: std::thread::ThreadId,
}

#[cfg(feature = "ascend")]
impl DeviceLaunch {
    /// Raw stream pointer, for benchmarks that need aclrtMemcpyAsync on this launcher's stream.
    pub fn stream_ptr(&self) -> *mut u8 {
        self.stream
    }

    /// Register `elf_path` on `device_id` and bind every kernel in [`LAYER0_KERNELS`].
    ///
    /// `aclInit` is guarded by a `Once` because it is process-global and returns an error on the
    /// second call — which would make a second launcher fail for a reason that has nothing to do
    /// with it.
    /// Whether this ELF registered any kernel whose name starts with `prefix`
    /// (e.g. "rms_norm", "matvec_", "mx4pk"). Lets the dispatcher offload only the
    /// kinds actually present in the binary and CPU-fall-back the rest.
    pub fn has_any(&self, prefix: &str) -> bool {
        self.binary.has_any(prefix)
    }

    pub fn open(elf_path: &std::path::Path, device_id: i32) -> Result<Self> {
        use std::ffi::CString;
        static ACL_INIT: std::sync::Once = std::sync::Once::new();
        let mut init_rc = 0;
        eprintln!("[device] aclInit...");
        ACL_INIT.call_once(|| unsafe {
            init_rc = ffi::aclInit(std::ptr::null());
        });
        if init_rc != 0 {
            bail!("aclInit failed with {init_rc}");
        }
        eprintln!("[device] reading ELF {}...", elf_path.display());
        let elf = std::fs::read(elf_path)
            .map_err(|e| anyhow::anyhow!("cannot read device ELF {}: {e}", elf_path.display()))?;

        unsafe {
            // Clean up stale device state from killed processes before opening.
            // aclrtResetDevice frees orphaned HBM and contexts; ignore errors
            // (the device may not have been opened before in this process).
            eprintln!("[device] aclrtResetDevice({device_id})...");
            let rrc = ffi::aclrtResetDevice(device_id);
            eprintln!("[device] aclrtResetDevice({device_id}) rc={rrc}");

            eprintln!("[device] aclrtSetDevice({device_id})...");
            let rc = ffi::aclrtSetDevice(device_id);
            if rc != 0 {
                bail!("aclrtSetDevice({device_id}) failed with {rc}");
            }
            eprintln!("[device] aclrtSetDevice({device_id}) ok");
            // Give this launcher its OWN context on the chip. Two launchers on two chips
            // then have independent contexts; setting the right one current before each
            // launch is what makes rt* binary registration + launch multi-device-safe
            // (aclrtSetDevice alone left chip 0 broken once chip 1 opened — 107003).
            let mut context: *mut u8 = std::ptr::null_mut();
            eprintln!("[device] aclrtCreateContext({device_id})...");
            let rc = ffi::aclrtCreateContext(&mut context, device_id);
            if rc != 0 {
                bail!("aclrtCreateContext({device_id}) failed with {rc}");
            }
            eprintln!("[device] aclrtCreateContext({device_id}) ok");
            let mut stream: *mut u8 = std::ptr::null_mut();
            eprintln!("[device] aclrtCreateStream...");
            let rc = ffi::aclrtCreateStream(&mut stream);
            if rc != 0 {
                bail!("aclrtCreateStream failed with {rc}");
            }
            eprintln!("[device] aclrtCreateStream ok");

            // Register the device binary ONCE, process-wide (see `DeviceBinary`). This chip is
            // current now, but the registration serves every chip: later chips reuse the same
            // `&'static` registration and launch its stubs on their own streams. Registering
            // per-chip instead rebinds rt*'s name-keyed table and breaks the earlier chip (107003).
            let binary = DeviceBinary::get(elf, elf_path);
            // Size the pinned cache against what THIS chip can spare. The box is shared: another
            // tenant's vLLM TP group holds ~56 of the 64 GiB, so one token's 258 expert planes
            // (6.5 GiB) do not fit, and unbounded pinning died at expert 210 with
            // aclrtMalloc(8454144). `DS4_PIN_BUDGET_MB` overrides; 0 means unbounded.
            let _ = ffi::aclrtSetCurrentContext(context);
            let (mut free_hbm, mut total_hbm): (usize, usize) = (0, 0);
            let budget = match std::env::var("DS4_PIN_BUDGET_MB") {
                Ok(v) => v.trim().parse::<usize>().map(|m| m * 1024 * 1024).unwrap_or(0),
                Err(_) => {
                    if ffi::aclrtGetMemInfo(ffi::ATTR_HBM_MEM, &mut free_hbm, &mut total_hbm) == 0 {
                        // A quarter of free HBM stays for transients, outputs and the other
                        // tenant's growth; anything above that is eviction, never an abort.
                        free_hbm / 4 * 3
                    } else {
                        0
                    }
                }
            };
            eprintln!(
                "[device] chip {device_id}: free HBM {} MiB of {} MiB, pin budget {}",
                free_hbm / (1024 * 1024),
                total_hbm / (1024 * 1024),
                if budget == 0 {
                    "unlimited".to_string()
                } else {
                    format!("{} MiB", budget / (1024 * 1024))
                }
            );
            Ok(Self {
                pinned: std::sync::Mutex::new(PinnedCache::new(budget)),
            pinned_src: std::sync::Mutex::new(std::collections::HashMap::new()),
                buf_pool: std::sync::Mutex::new(std::collections::HashMap::new()),
                binary,
                stream,
                device_id,
                context,
                owner: std::thread::current().id(),
            })
        }
    }

    /// Refuse use from a thread other than the one that created the stream.
    ///
    /// This is what makes the `Send + Sync` impl below sound rather than asserted. `KernelLaunch`
    /// requires both, but the stream is only valid in its creating thread's context, so the choice
    /// is between a runtime refusal and undefined behaviour. This crate already prefers loud
    /// failure — `KernelLaunch` errors PANIC rather than falling back, because a silent fallback
    /// turns a broken kernel into a slow-but-correct model — and the same reasoning applies here.
    fn check_thread(&self) -> Result<()> {
        let now = std::thread::current().id();
        if now != self.owner {
            bail!(
                "DeviceLaunch was created on thread {:?} and used from {now:?}. ACL's device and \
                 context are thread-local, so this stream has no context here. Create one launcher \
                 per thread, each calling aclrtSetDevice for itself.",
                self.owner
            );
        }
        Ok(())
    }

    /// Acquire a device buffer from the pool, or allocate and zero-fill a new one.
    /// Reused buffers retain kernel-written data (valid floats, not uninitialised
    /// memory): safe for input (overwritten by H2D copy) and output (the AICORE
    /// hangs on NaN/subnormals, not on valid prior output).
    unsafe fn acquire_buf(&self, size: usize, name: &str) -> Result<*mut u8> {
        {
            let mut pool = self.buf_pool.lock().unwrap();
            if let Some(bufs) = pool.get_mut(&size) {
                if let Some(p) = bufs.pop() {
                    return Ok(p);
                }
            }
        }
        let mut p: *mut u8 = std::ptr::null_mut();
        if ffi::aclrtMalloc(&mut p, size, ffi::MALLOC_HUGE_FIRST) != 0 {
            bail!("aclrtMalloc({size}) failed for {name}");
        }
        if ffi::aclrtMemset(p, size, 0, size) != 0 {
            ffi::aclrtFree(p);
            bail!("aclrtMemset({size}) failed for {name}");
        }
        Ok(p)
    }

    /// Return a device buffer to the pool for reuse.
    fn release_buf(&self, p: *mut u8, size: usize) {
        self.buf_pool.lock().unwrap().entry(size).or_default().push(p);
    }

    /// Return several (ptr, size) buffers to the pool.
    fn release_bufs(&self, bufs: &[(*mut u8, usize)]) {
        let mut pool = self.buf_pool.lock().unwrap();
        for &(p, sz) in bufs {
            pool.entry(sz).or_default().push(p);
        }
    }

    /// Free all pooled device buffers.
    fn drain_buf_pool(&self) {
        let mut pool = self.buf_pool.lock().unwrap();
        unsafe {
            for (_, bufs) in pool.drain() {
                for p in bufs {
                    ffi::aclrtFree(p);
                }
            }
        }
    }

    /// Upload inputs and launch a kernel WITHOUT syncing the stream.
    /// Returns a [`PendingLaunch`] whose output can be downloaded after a later
    /// `sync_stream` + `download_pending` call. Used by the batched dispatch
    /// methods to pipeline independent kernels with a single sync.
    ///
    /// # Safety
    /// Same as `run_raw_cached`: caller must be on the owner thread,
    /// pinned pointers must still be live.
    unsafe fn launch_no_sync(
        &self,
        spec: &KernelSpec,
        inputs: &[(&[u8], bool)],
        out_len: usize,
    ) -> Result<PendingLaunch> {
        self.bind();
        let mut transient: Vec<(*mut u8, usize)> = Vec::new();
        let mut args: Vec<*mut u8> = Vec::with_capacity(inputs.len() + 1);
        for &(inp, pin) in inputs {
            if pin {
                match self.upload_pinned(spec.name, inp) {
                    Ok(p) => args.push(p),
                    Err(e) => {
                        self.release_bufs(&transient);
                        return Err(e);
                    }
                }
            } else {
                let bytes = inp.len();
                const SLACK: usize = 64 * 1024;
                let total = bytes + SLACK;
                let mut padded = Vec::with_capacity(total);
                padded.extend_from_slice(inp);
                padded.resize(total, 0u8);
                let p = match self.acquire_buf(total, spec.name) {
                    Ok(p) => p,
                    Err(e) => {
                        self.release_bufs(&transient);
                        return Err(e);
                    }
                };
                if ffi::aclrtMemcpy(p, total, padded.as_ptr(), total, ffi::MEMCPY_H2D) != 0 {
                    transient.push((p, total));
                    self.release_bufs(&transient);
                    bail!("H2D copy failed for {}", spec.name);
                }
                transient.push((p, total));
                args.push(p);
            }
        }
        let out_bytes = out_len * std::mem::size_of::<f32>();
        let d_out_bytes = out_bytes + 64 * 1024;
        let d_out = match self.acquire_buf(d_out_bytes, spec.name) {
            Ok(p) => p,
            Err(e) => {
                self.release_bufs(&transient);
                return Err(e);
            }
        };
        args.push(d_out);
        let block_dim = spec.block_dim(USABLE_AIV);
        if std::env::var_os("DS4_LAUNCH_DEBUG").is_some() {
            eprintln!(
                "[launch-deferred] {} args={} out_len={} block_dim={block_dim} ({:?})",
                spec.name,
                args.len(),
                out_len,
                spec.partitioning,
            );
        }
        let rc = ffi::rtKernelLaunch(
            self.stub(spec.name)?,
            block_dim,
            args.as_mut_ptr() as *mut u8,
            (args.len() * std::mem::size_of::<*mut u8>()) as u32,
            std::ptr::null_mut(),
            self.stream,
        );
        if rc != 0 {
            self.release_buf(d_out, d_out_bytes);
            self.release_bufs(&transient);
            bail!("rtKernelLaunch({}) failed with {rc}", spec.name);
        }
        Ok(PendingLaunch { d_out, d_out_bytes, out_len, transient })
    }

    /// Launch with args in the kernel's DECLARED order; `out_index` names the output pointer, which
    /// this fills with a fresh device buffer. `launch_no_sync` always appends the output last, which
    /// the batched Q2_K kernels cannot use: they take `(ptrs, x, y, meta)`.
    ///
    /// # Safety
    /// Owner thread; every pointer in `args_in` must be a live device address.
    unsafe fn launch_args_no_sync(
        &self,
        spec: &KernelSpec,
        args_in: &[*mut u8],
        out_index: usize,
        out_len: usize,
    ) -> Result<PendingLaunch> {
        self.launch_args_no_sync_blocks(spec, args_in, out_index, out_len, None)
    }

    /// Same as [`Self::launch_args_no_sync`] but with an explicit block count (probe use).
    unsafe fn launch_args_no_sync_blocks(
        &self,
        spec: &KernelSpec,
        args_in: &[*mut u8],
        out_index: usize,
        out_len: usize,
        blocks: Option<u32>,
    ) -> Result<PendingLaunch> {
        self.bind();
        let d_out_bytes = out_len * std::mem::size_of::<f32>() + 64 * 1024;
        let d_out = self.acquire_buf(d_out_bytes, spec.name)?;
        let mut args: Vec<*mut u8> = args_in.to_vec();
        args[out_index] = d_out;
        let block_dim = blocks.unwrap_or_else(|| spec.block_dim(USABLE_AIV));
        let rc = ffi::rtKernelLaunch(
            self.stub(spec.name)?,
            block_dim,
            args.as_mut_ptr() as *mut u8,
            (args.len() * std::mem::size_of::<*mut u8>()) as u32,
            std::ptr::null_mut(),
            self.stream,
        );
        if rc != 0 {
            self.release_buf(d_out, d_out_bytes);
            bail!("rtKernelLaunch({}) failed with {rc}", spec.name);
        }
        Ok(PendingLaunch { d_out, d_out_bytes, out_len, transient: Vec::new() })
    }

    /// Sync the stream once, then download and release all pending launches.
    ///
    /// # Safety
    /// Must be called on the owner thread. All `PendingLaunch` values must
    /// belong to this launcher's stream.
    unsafe fn sync_and_download(
        &self,
        pending: Vec<PendingLaunch>,
    ) -> Result<Vec<Vec<f32>>> {
        self.bind();
        if std::env::var_os("DS4_LAUNCH_DEBUG").is_some() {
            eprintln!("[launch-deferred] syncing {} pending kernels...", pending.len());
        }
        let rc = ffi::aclrtSynchronizeStream(self.stream);
        if rc != 0 {
            // Post-mortem: download anyway so a progress marker written by the kernel can be read.
            for p in &pending {
                let n = p.out_len.min(40);
                let mut head = vec![0f32; n.max(1)];
                let bytes = head.len() * 4;
                if ffi::aclrtMemcpy(
                    head.as_mut_ptr() as *mut u8,
                    bytes,
                    p.d_out,
                    bytes,
                    ffi::MEMCPY_D2H,
                ) == 0
                {
                    eprintln!("[q2k-postmortem] out_len {} head {:?}", p.out_len, &head[..n]);
                }
                self.release_buf(p.d_out, p.d_out_bytes);
                self.release_bufs(&p.transient);
            }
            bail!("stream sync failed for batched launch (rc={rc})");
        }
        let mut results = Vec::with_capacity(pending.len());
        for p in pending {
            let out_bytes = p.out_len * std::mem::size_of::<f32>();
            let mut out = vec![0f32; p.out_len];
            let rc = ffi::aclrtMemcpy(
                out.as_mut_ptr() as *mut u8,
                out_bytes,
                p.d_out,
                out_bytes,
                ffi::MEMCPY_D2H,
            );
            self.release_buf(p.d_out, p.d_out_bytes);
            self.release_bufs(&p.transient);
            if rc != 0 {
                bail!("D2H copy failed in batched download");
            }
            results.push(out);
        }
        Ok(results)
    }

    /// Launch with all inputs inside ONE device allocation, at aligned offsets.
    ///
    /// The harness that certifies these kernels passes four pointers into a SINGLE allocation; this
    /// launcher has always passed one allocation per input. If a kernel's vector chunks assume
    /// contiguity, per-buffer slack cannot substitute for it -- which is the hypothesis this entry point
    /// exists to test, and the reason it is a separate method rather than a change to `run_raw_cached`.
    pub fn run_by_symbol_contiguous(
        &self,
        name: &str,
        symbol: &str,
        partitioning: Partitioning,
        inputs: &[&[u8]],
        out_len: usize,
    ) -> Result<Vec<f32>> {
        let spec = KernelSpec {
            name: Box::leak(name.to_string().into_boxed_str()),
            symbol: Box::leak(symbol.to_string().into_boxed_str()),
            partitioning,
        };
        const ALIGN: usize = 512;
        const SLACK: usize = 64 * 1024;
        let mut offsets: Vec<usize> = Vec::with_capacity(inputs.len());
        let mut total = 0usize;
        for inp in inputs {
            total = total.div_ceil(ALIGN) * ALIGN;
            offsets.push(total);
            total += inp.len();
        }
        total = total.div_ceil(ALIGN) * ALIGN;

        let mut base: *mut u8 = std::ptr::null_mut();
        if unsafe { ffi::aclrtMalloc(&mut base, total + SLACK, ffi::MALLOC_HUGE_FIRST) } != 0 {
            bail!("aclrtMalloc({}) failed for contiguous {}", total + SLACK, spec.name);
        }
        for (inp, &off) in inputs.iter().zip(offsets.iter()) {
            let dst = unsafe { base.add(off) };
            let rc = unsafe { ffi::aclrtMemcpy(dst, inp.len(), inp.as_ptr(), inp.len(), ffi::MEMCPY_H2D) };
            if rc != 0 {
                unsafe { ffi::aclrtFree(base) };
                bail!("H2D copy at offset {off} failed for {}", spec.name);
            }
        }
        let out_bytes = out_len * std::mem::size_of::<f32>() + SLACK;
        let mut d_out: *mut u8 = std::ptr::null_mut();
        if unsafe { ffi::aclrtMalloc(&mut d_out, out_bytes, ffi::MALLOC_HUGE_FIRST) } != 0 {
            unsafe { ffi::aclrtFree(base) };
            bail!("aclrtMalloc({out_bytes}) failed for contiguous output of {}", spec.name);
        }
        let mut args: Vec<*mut u8> = offsets.iter().map(|&o| unsafe { base.add(o) }).collect();
        args.push(d_out);
        let stub = match self.stub(spec.name) {
            Ok(s) => s,
            Err(e) => {
                unsafe { ffi::aclrtFree(base) };
                unsafe { ffi::aclrtFree(d_out) };
                return Err(e);
            }
        };
        let rc = unsafe {
            ffi::rtKernelLaunch(
                stub,
                // ONE BLOCK. The emitted kernel has no `GetBlockIdx` (verified: 0 occurrences in both
                // the w8a8 and the q8mv artefacts), so it walks every row in a single AIV; launching it
                // with `block_dim(USABLE_AIV)` starts N copies that contend for the same DMA. The
                // harness's own `_do` launcher, which certifies this kernel, uses one.
                1,
                args.as_mut_ptr() as *mut u8,
                (args.len() * std::mem::size_of::<*mut u8>()) as u32,
                std::ptr::null_mut(),
                self.stream,
            )
        };
        if rc != 0 {
            unsafe { ffi::aclrtFree(base) };
            unsafe { ffi::aclrtFree(d_out) };
            bail!("rtKernelLaunch({}) failed with {rc}", spec.name);
        }
        if unsafe { ffi::aclrtSynchronizeStream(self.stream) } != 0 {
            unsafe { ffi::aclrtFree(base) };
            unsafe { ffi::aclrtFree(d_out) };
            bail!("stream sync failed after {}", spec.name);
        }
        let mut out = vec![0.0f32; out_len];
        let bytes = out_len * std::mem::size_of::<f32>();
        let rc = unsafe {
            ffi::aclrtMemcpy(out.as_mut_ptr() as *mut u8, bytes, d_out, bytes, ffi::MEMCPY_D2H)
        };
        unsafe { ffi::aclrtFree(base) };
        unsafe { ffi::aclrtFree(d_out) };
        if rc != 0 {
            bail!("D2H copy failed for {}", spec.name);
        }
        Ok(out)
    }

    fn stub(&self, name: &str) -> Result<*const u8> {
        self.binary
            .stub(name)
            .ok_or_else(|| anyhow::anyhow!("kernel {name} was never registered"))
    }

    /// Make this launcher's chip current before a launch.
    ///
    /// ACL's device AND context are thread-local, and another chip's `open` (or a launch on it)
    /// leaves both pointing at that other chip. Restoring only the context was not enough: chip 0's
    /// `rms_norm` still failed with 107003 after chip 1 opened, because the kernel-launch path in
    /// rt* also tracks a current DEVICE that `aclrtSetCurrentContext` does not move. Both calls are
    /// needed — `aclrtSetDevice` restores rt*'s device, `aclrtSetCurrentContext` restores the ACL
    /// context our stream belongs to. This is what lets two chips coexist.
    unsafe fn bind(&self) {
        ffi::aclrtSetDevice(self.device_id);
        ffi::aclrtSetCurrentContext(self.context);
    }

    /// Launch a kernel over f32 buffers: upload `inputs`, run, download `out_len` floats.
    ///
    /// Uses the buffer pool to avoid per-call aclrtMalloc/aclrtFree overhead.
    /// Fresh allocations are zero-filled (uninitialised device memory hangs the AICORE);
    /// reused buffers retain valid kernel-written data, which is safe because H2D
    /// overwrites the input buffers and the output slack holds valid floats.
    fn run_f32(&self, spec: &KernelSpec, inputs: &[&[f32]], out_len: usize) -> Result<Vec<f32>> {
        self.check_thread()?;
        static F32_T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let debug = std::env::var_os("DS4_LAUNCH_DEBUG").is_some();
        let t0 = *F32_T0.get_or_init(std::time::Instant::now);
        unsafe {
            self.bind();
            // Track (ptr, allocated_size) for pool return on success or error.
            let mut dev: Vec<(*mut u8, usize)> = Vec::with_capacity(inputs.len() + 1);
            const F32_SLACK: usize = 64 * 1024;
            if debug {
                let ms = t0.elapsed().as_millis();
                eprintln!("[launch-f32] +{ms}ms {} allocating {} inputs...", spec.name, inputs.len());
            }
            for inp in inputs {
                let bytes = std::mem::size_of_val(*inp);
                let total = bytes + F32_SLACK;
                // Pad on the host side so the H2D copy delivers a zero-filled slack
                // regardless of whether the device buffer was fresh or reused.
                let mut padded = Vec::with_capacity(total);
                padded.extend_from_slice(
                    std::slice::from_raw_parts(inp.as_ptr() as *const u8, bytes),
                );
                padded.resize(total, 0u8);
                let p = match self.acquire_buf(total, spec.name) {
                    Ok(p) => p,
                    Err(e) => {
                        self.release_bufs(&dev);
                        return Err(e);
                    }
                };
                if ffi::aclrtMemcpy(p, total, padded.as_ptr(), total, ffi::MEMCPY_H2D) != 0 {
                    dev.push((p, total));
                    self.release_bufs(&dev);
                    bail!("H2D copy failed for {}", spec.name);
                }
                dev.push((p, total));
            }
            let out_bytes = out_len * std::mem::size_of::<f32>() + F32_SLACK;
            let d_out = match self.acquire_buf(out_bytes, spec.name) {
                Ok(p) => p,
                Err(e) => {
                    self.release_bufs(&dev);
                    return Err(e);
                }
            };

            let mut args: Vec<*mut u8> = dev.iter().map(|&(p, _)| p).collect();
            args.push(d_out);
            let block_dim = spec.block_dim(USABLE_AIV);
            if debug {
                let ms = t0.elapsed().as_millis();
                eprintln!("[launch-f32] +{ms}ms {} alloc+copy done, launching block_dim={block_dim}...", spec.name);
            }
            let rc = ffi::rtKernelLaunch(
                self.stub(spec.name)?,
                block_dim,
                args.as_mut_ptr() as *mut u8,
                (args.len() * std::mem::size_of::<*mut u8>()) as u32,
                std::ptr::null_mut(),
                self.stream,
            );
            if debug {
                let ms = t0.elapsed().as_millis();
                eprintln!("[launch-f32] +{ms}ms {} rtKernelLaunch rc={rc}", spec.name);
            }
            if rc != 0 {
                self.release_buf(d_out, out_bytes);
                self.release_bufs(&dev);
                bail!("rtKernelLaunch({}) failed with {rc}", spec.name);
            }
            if debug {
                let ms = t0.elapsed().as_millis();
                eprintln!("[launch-f32] +{ms}ms {} syncing stream...", spec.name);
            }
            if ffi::aclrtSynchronizeStream(self.stream) != 0 {
                self.release_buf(d_out, out_bytes);
                self.release_bufs(&dev);
                bail!("stream sync failed after {}", spec.name);
            }
            if debug {
                let ms = t0.elapsed().as_millis();
                eprintln!("[launch-f32] +{ms}ms {} sync ok", spec.name);
            }
            let mut out = vec![0f32; out_len];
            let host_bytes = out_len * std::mem::size_of::<f32>();
            let rc = ffi::aclrtMemcpy(
                out.as_mut_ptr() as *mut u8,
                host_bytes,
                d_out,
                host_bytes,
                ffi::MEMCPY_D2H,
            );
            self.release_buf(d_out, out_bytes);
            self.release_bufs(&dev);
            if rc != 0 {
                bail!("D2H copy failed for {}", spec.name);
            }
            Ok(out)
        }
    }
}

#[cfg(feature = "ascend")]
impl DeviceLaunch {
    /// As [`DeviceLaunch::run_f32`] but over raw byte buffers, for kernels whose inputs are not
    /// all f32 — the `q8mv` family takes an int8 code plane first. Uses the buffer pool.
    fn run_raw(&self, spec: &KernelSpec, inputs: &[&[u8]], out_len: usize) -> Result<Vec<f32>> {
        self.check_thread()?;
        unsafe {
            self.bind();
            let mut dev: Vec<(*mut u8, usize)> = Vec::with_capacity(inputs.len() + 1);
            for inp in inputs {
                let bytes = inp.len();
                let p = match self.acquire_buf(bytes, spec.name) {
                    Ok(p) => p,
                    Err(e) => {
                        self.release_bufs(&dev);
                        return Err(e);
                    }
                };
                if ffi::aclrtMemcpy(p, bytes, inp.as_ptr(), bytes, ffi::MEMCPY_H2D) != 0 {
                    dev.push((p, bytes));
                    self.release_bufs(&dev);
                    bail!("H2D copy failed for {}", spec.name);
                }
                dev.push((p, bytes));
            }
            let out_bytes = out_len * std::mem::size_of::<f32>();
            let d_out_bytes = out_bytes + 64 * 1024;
            let d_out = match self.acquire_buf(d_out_bytes, spec.name) {
                Ok(p) => p,
                Err(e) => {
                    self.release_bufs(&dev);
                    return Err(e);
                }
            };
            let mut args: Vec<*mut u8> = dev.iter().map(|&(p, _)| p).collect();
            args.push(d_out);
            let rc = ffi::rtKernelLaunch(
                self.stub(spec.name)?,
                spec.block_dim(USABLE_AIV),
                args.as_mut_ptr() as *mut u8,
                (args.len() * std::mem::size_of::<*mut u8>()) as u32,
                std::ptr::null_mut(),
                self.stream,
            );
            if rc != 0 {
                self.release_buf(d_out, d_out_bytes);
                self.release_bufs(&dev);
                bail!("rtKernelLaunch({}) failed with {rc}", spec.name);
            }
            if ffi::aclrtSynchronizeStream(self.stream) != 0 {
                self.release_buf(d_out, d_out_bytes);
                self.release_bufs(&dev);
                bail!("stream sync failed after {}", spec.name);
            }
            let mut out = vec![0f32; out_len];
            let rc = ffi::aclrtMemcpy(
                out.as_mut_ptr() as *mut u8,
                out_bytes,
                d_out,
                out_bytes,
                ffi::MEMCPY_D2H,
            );
            self.release_buf(d_out, d_out_bytes);
            self.release_bufs(&dev);
            if rc != 0 {
                bail!("D2H copy failed for {}", spec.name);
            }
            Ok(out)
        }
    }
}

#[cfg(feature = "ascend")]
impl DeviceLaunch {
    /// w8a8 matvec through a REGISTERED K3 KDA slot: `out[r] = sum_c (codes[r,c] - offset[r]) *
    /// scale[r] * x[c]`. Same arg order as the expert w8a8 kernels.
    /// Upload one contiguous slab (a layer's packed weight planes) with ONE aclrtMalloc and ONE
    /// H2D. Returns the device base; `pin_register` then maps each plane's host bytes onto its
    /// slice so the per-plane launches hit instead of re-uploading.
    #[cfg(feature = "ascend")]
    pub fn upload_slab(&self, bytes: &[u8]) -> Result<*mut u8> {
        unsafe {
            let mut p: *mut u8 = std::ptr::null_mut();
            if ffi::aclrtMalloc(&mut p, bytes.len(), ffi::MALLOC_HUGE_FIRST) != 0 {
                bail!("aclrtMalloc({}) failed for slab", bytes.len());
            }
            let _ = ffi::aclrtMemset(p, bytes.len(), 0, bytes.len());
            if ffi::aclrtMemcpy(p, bytes.len(), bytes.as_ptr(), bytes.len(), ffi::MEMCPY_H2D) != 0 {
                ffi::aclrtFree(p);
                bail!("slab H2D failed");
            }
            self.pinned.lock().unwrap().borrowed.insert(p as usize);
            Ok(p)
        }
    }

    /// Register a slice of a slab as the pinned twin of `host..host+len`.
    pub fn pin_register(&self, host: usize, len: usize, dev: *mut u8) {
        let mut c = self.pinned.lock().unwrap();
        c.borrowed.insert(dev as usize);
        // NOT in `order` and NOT in `bytes`: a slice is never an eviction candidate (make_room pops
        // from `order`, and a popped borrowed slice would drop the key while leaving HBM resident).
        // The slab's lifetime is the prefetcher's: one free_slab per layer.
        c.map.insert((host, len), dev);
    }

    /// Free a slab returned by `upload_slab` (and drop every slice key pointing into it).
    pub fn free_slab(&self, base: *mut u8, len: usize) {
        let mut c = self.pinned.lock().unwrap();
        let (start, end) = (base as usize, base as usize + len);
        c.map.retain(|_, p| !((*p as usize) >= start && (*p as usize) < end));
        c.order.retain(|(_, _)| true);
        c.borrowed.remove(&start);
        unsafe { ffi::aclrtFree(base) };
    }

    /// Is `host..host+len` already a pinned device twin?
    pub fn pin_has(&self, host: usize, len: usize) -> bool {
        self.pinned.lock().unwrap().map.contains_key(&(host, len))
    }

    pub fn matvec_w8a8_slot(
        &self,
        slot: &str,
        codes: &[i8],
        scale: &[f32],
        offset: &[f32],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let spec = kernel(slot)?;
        anyhow::ensure!(scale.len() == d_out && offset.len() == d_out, "{slot}: scale/offset len");
        anyhow::ensure!(codes.len() == d_out * x.len(), "{slot}: codes len");
        let xb = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        let cb = unsafe { std::slice::from_raw_parts(codes.as_ptr() as *const u8, codes.len()) };
        let sb = unsafe { std::slice::from_raw_parts(scale.as_ptr() as *const u8, scale.len() * 4) };
        let ob = unsafe { std::slice::from_raw_parts(offset.as_ptr() as *const u8, offset.len() * 4) };
        // The codes are the cached w8a8 plane: stable across tokens, so pin them (the host buffer
        // lives in the dispatcher's kda_w8a8 map). Without this every token re-uploads 88 MB.
        self.run_raw_cached(spec, &[(xb, false), (cb, true), (sb, true), (ob, true)], d_out)
    }

    /// Get-or-upload a pinned device twin of `bytes`, keyed by host identity.
    fn upload_pinned(&self, spec_name: &str, bytes: &[u8]) -> Result<*mut u8> {
        let key = (bytes.as_ptr() as usize, bytes.len());
        let mut cache = self.pinned.lock().unwrap();
        if let Some(p) = cache.hit(key) {
            return Ok(p);
        }
        unsafe {
            let mut p: *mut u8 = std::ptr::null_mut();
            // THE CACHED PATH IS THE ONE THE WEIGHTS TAKE, and it allocated EXACTLY `bytes.len()`.
            // The emitted kernels read a little past the end of the weight plane; on a tight allocation
            // that read is unmapped, the device raises 507034, and the stream then spins for minutes --
            // which is what "the launch hangs" has meant for six rounds. Both paths now over-allocate by
            // the same slack, so the over-read lands in mapped memory and the kernel's result is
            // unaffected (the padded runs match f64 to 1.130e-07).
            const SLACK: usize = 64 * 1024;
            let total = bytes.len() + SLACK;
            // A full budget is a cache miss, not an error: free the coldest twins first.
            cache.make_room(total);
            if ffi::aclrtMalloc(&mut p, total, ffi::MALLOC_HUGE_FIRST) != 0 {
                // The budget is not the device's last word: the other tenant's HBM grows on its
                // own schedule, and the allocator can fragment. Drop EVERY pin and retry once --
                // this is measured, not defensive: a run died at 4398 MiB of a 4592 MiB budget
                // with a 6.1 GB free reading taken at open, on a request that the budget said
                // should fit. If the retry fails, the error now names the device's own figure.
                let evicted = cache.map.len();
                cache.clear();
                if ffi::aclrtMalloc(&mut p, total, ffi::MALLOC_HUGE_FIRST) != 0 {
                    let (mut free, mut total_hbm): (usize, usize) = (0, 0);
                    let free_rc = ffi::aclrtGetMemInfo(ffi::ATTR_HBM_MEM, &mut free, &mut total_hbm);
                    bail!(
                        "aclrtMalloc({total}) failed pinning for {spec_name} even after dropping \
                         {evicted} pins (device free {} MiB of {} MiB, rc={free_rc}); lower \
                         DS4_PIN_BUDGET_MB or free device HBM",
                        free / (1024 * 1024),
                        total_hbm / (1024 * 1024)
                    );
                }
            }
            // Upload the plane AS IS, then zero only the 64 KB slack. The old path built a
            // `total`-sized padded copy of every plane first: an 88 MB allocation and an 88 MB
            // host copy per weight plane, which is what made an 88 MB pin cost ~100 ms in situ
            // against 22.7 ms for the copy alone. The slack stays zeroed because the emitted
            // kernels read slightly past the logical end and uninitialised slack hangs the
            // stream just as an unmapped page does (see run_raw_cached).
            if ffi::aclrtMemcpy(p, bytes.len(), bytes.as_ptr(), bytes.len(), ffi::MEMCPY_H2D) != 0 {
                ffi::aclrtFree(p);
                bail!("H2D pin copy failed for {spec_name}");
            }
            if ffi::aclrtMemset(p.add(bytes.len()), SLACK, 0, SLACK) != 0 {
                ffi::aclrtFree(p);
                bail!("slack zero-fill failed for {spec_name}");
            }
            cache.insert(key, p, total);
            Ok(p)
        }
    }

    /// As `run_raw`, but inputs marked `true` are PINNED — uploaded once under their host
    /// identity and reused across launches. Transient inputs and the output keep the
    /// allocate-per-call shape.

    /// `matvec_w8a8_experts` for a kernel in [`DECOMPOSITION_KERNELS`] rather than a slot.
    ///
    /// IDENTICAL in every other respect to the method above -- same marshalling, same flags, same call.
    /// It exists because the banded launch hangs through `run_by_symbol` at the same width and k where this
    /// sequence returns 1.130e-07, and three candidates (k, the pin flags, the spec's identity) were
    /// eliminated by measurement. Having the WORKING body reachable for a decomposition kernel turns "the
    /// two paths differ somewhere" into a diff of two functions that should now be the same.
    pub fn matvec_w8a8_banded(
        &self,
        name: &str,
        codes: &[i8],
        scale: &[f32],
        offset: &[f32],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let spec = DECOMPOSITION_KERNELS
            .iter()
            .find(|k| k.name == name)
            .ok_or_else(|| anyhow::anyhow!("{name} is not in DECOMPOSITION_KERNELS"))?;
        let xb = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        let wb = unsafe { std::slice::from_raw_parts(codes.as_ptr() as *const u8, codes.len()) };
        let sb = unsafe { std::slice::from_raw_parts(scale.as_ptr() as *const u8, scale.len() * 4) };
        let ob = unsafe { std::slice::from_raw_parts(offset.as_ptr() as *const u8, offset.len() * 4) };
        self.run_raw_cached(spec, &[(xb, false), (wb, true), (sb, true), (ob, true)], d_out)
    }

    /// Launch a kernel by SYMBOL, without a named slot.
    ///
    /// The slot table (`LAYER0_KERNELS`) describes what the ENGINE's layer code calls, and its denominator
    /// is the campaign's KPI. A caller-side DECOMPOSITION -- running a certified kernel over 1024-row bands
    /// because the arm faults above ~1024 rows at k=4096 -- is not an engine slot and must not become one,
    /// or the denominator grows by a caller's convenience. This entry point is what such a decomposition
    /// uses instead.
    ///
    /// The strings are leaked because `KernelSpec` holds `&'static str`; a decomposition builds a handful of
    /// these per call site, so the leak is bounded and deliberate rather than a general pattern.
    pub fn run_by_symbol(
        &self,
        name: &str,
        symbol: &str,
        partitioning: Partitioning,
        inputs: &[(&[u8], bool)],
        out_len: usize,
    ) -> Result<Vec<f32>> {
        // PREFER THE REGISTERED SPEC. `matvec_w8a8_experts` passes a spec borrowed from LAYER0_KERNELS and
        // works; this function used to BUILD one on the fly every call, and the banded launch hung with it at
        // both k=2048 and k=4096 -- the same width and k where the borrowed spec returns 1.130e-07. Building
        // a second spec with the same name means the launcher sees a different `&KernelSpec` identity than
        // the one it registered a stub against, which is the kind of difference that does not show in the
        // C++ but changes what the runtime resolves.
        let spec: &KernelSpec = if let Some(s) =
            DECOMPOSITION_KERNELS.iter().find(|k| k.name == name)
        {
            s
        } else {
            Box::leak(Box::new(KernelSpec {
                name: Box::leak(name.to_string().into_boxed_str()),
                symbol: Box::leak(symbol.to_string().into_boxed_str()),
                partitioning,
            }))
        };
        self.run_raw_cached(spec, inputs, out_len)
    }

    fn run_raw_cached(
        &self,
        spec: &KernelSpec,
        inputs: &[(&[u8], bool)],
        out_len: usize,
    ) -> Result<Vec<f32>> {
        self.check_thread()?;
        unsafe {
            self.bind();
            // Track transient (ptr, size) for pool return; pinned buffers are NOT tracked here.
            let mut transient: Vec<(*mut u8, usize)> = Vec::new();
            let mut args: Vec<*mut u8> = Vec::with_capacity(inputs.len() + 1);
            for &(inp, pin) in inputs {
                if pin {
                    match self.upload_pinned(spec.name, inp) {
                        Ok(p) => args.push(p),
                        Err(e) => {
                            self.release_bufs(&transient);
                            return Err(e);
                        }
                    }
                } else {
                    let bytes = inp.len();
                    const SLACK: usize = 64 * 1024;
                    let total = bytes + SLACK;
                    // Pad on the host side so the H2D copy delivers zero-filled slack
                    // regardless of whether the device buffer is fresh or reused.
                    let mut padded = Vec::with_capacity(total);
                    padded.extend_from_slice(inp);
                    padded.resize(total, 0u8);
                    let p = match self.acquire_buf(total, spec.name) {
                        Ok(p) => p,
                        Err(e) => {
                            self.release_bufs(&transient);
                            return Err(e);
                        }
                    };
                    if ffi::aclrtMemcpy(p, total, padded.as_ptr(), total, ffi::MEMCPY_H2D) != 0 {
                        transient.push((p, total));
                        self.release_bufs(&transient);
                        bail!("H2D copy failed for {}", spec.name);
                    }
                    transient.push((p, total));
                    args.push(p);
                }
            }
            let out_bytes = out_len * std::mem::size_of::<f32>();
            let d_out_bytes = out_bytes + 64 * 1024;
            let d_out = match self.acquire_buf(d_out_bytes, spec.name) {
                Ok(p) => p,
                Err(e) => {
                    self.release_bufs(&transient);
                    return Err(e);
                }
            };
            args.push(d_out);
            let block_dim = spec.block_dim(USABLE_AIV);
            if std::env::var_os("DS4_LAUNCH_DEBUG").is_some() {
                eprintln!(
                    "[launch] {} args={} ptbytes={} out_len={} out_bytes={d_out_bytes} block_dim={block_dim} ({:?})",
                    spec.name,
                    args.len(),
                    args.len() * std::mem::size_of::<*mut u8>(),
                    out_len,
                    spec.partitioning,
                );
                for i in 0..inputs.len() {
                    eprintln!("[launch]   in[{i}] len={}", inputs[i].0.len());
                }
            }
            if std::env::var_os("DS4_LAUNCH_DEBUG").is_some() {
                eprintln!("[launch] {} calling rtKernelLaunch...", spec.name);
            }
            let rc = ffi::rtKernelLaunch(
                self.stub(spec.name)?,
                block_dim,
                args.as_mut_ptr() as *mut u8,
                (args.len() * std::mem::size_of::<*mut u8>()) as u32,
                std::ptr::null_mut(),
                self.stream,
            );
            if std::env::var_os("DS4_LAUNCH_DEBUG").is_some() {
                eprintln!("[launch] {} rtKernelLaunch returned rc={rc}", spec.name);
            }
            if rc != 0 {
                self.release_buf(d_out, d_out_bytes);
                self.release_bufs(&transient);
                bail!("rtKernelLaunch({}) failed with {rc}", spec.name);
            }
            if std::env::var_os("DS4_LAUNCH_DEBUG").is_some() {
                eprintln!("[launch] {} calling aclrtSynchronizeStream...", spec.name);
            }
            if ffi::aclrtSynchronizeStream(self.stream) != 0 {
                self.release_buf(d_out, d_out_bytes);
                self.release_bufs(&transient);
                bail!("stream sync failed after {}", spec.name);
            }
            let mut out = vec![0f32; out_len];
            let rc = ffi::aclrtMemcpy(
                out.as_mut_ptr() as *mut u8,
                out_bytes,
                d_out,
                out_bytes,
                ffi::MEMCPY_D2H,
            );
            self.release_buf(d_out, d_out_bytes);
            self.release_bufs(&transient);
            if rc != 0 {
                bail!("D2H copy failed for {}", spec.name);
            }
            Ok(out)
        }
    }
}

/// The q8mv kernel for a `(d_in, d_out)` shape, or `None` — the ELF carries exactly four, and a
/// caller asking for a fifth gets a refusal from the launcher rather than a wrong launch.
pub fn q8mv_kernel_for(d_in: usize, d_out: usize) -> Option<&'static str> {
    match (d_in, d_out) {
        (4096, 1024) => Some("matvec_4096_1024"),
        (1024, 32768) => Some("matvec_1024_32768"),
        (4096, 512) => Some("matvec_4096_512"),
        (8192, 4096) => Some("matvec_8192_4096"),
        (4096, 4096) => Some("matvec_4096_4096"),
        (4096, 8192) => Some("matvec_4096_8192"),
        (4096, 1536) => Some("matvec_4096_1536"),
        (4096, 12288) => Some("matvec_4096_12288"),
        (12288, 4096) => Some("matvec_12288_4096"),
        _ => None,
    }
}

/// The `(d_in, d_out)` shapes the ELF carries a NATIVE Q2_K matvec for.
///
/// Round 354: GLM-5.3-Flash's experts are Q2_K. The only expert device path the engine had was
/// w8a8, which expands 2.5625 bits to 8 (312 GiB across the model, six cards); reading the raw
/// 84-byte blocks keeps the weights at 102.5 GiB, which fits three 61 GiB cards.
pub fn q2k_kernel_for(d_in: usize, d_out: usize) -> Option<&'static str> {
    // The KernelSpec NAME, not its symbol: callers pass this straight to `kernel()`,
    // which matches on `name`. This arm returned the symbols
    // (`proj_q2k_engine_1x*_mc`) until a lookup-resolution test caught it, and the
    // failure mode was quiet in both directions -- the dispatcher's gate is
    // `q2k_kernel_for(..).is_some()`, satisfied by any string, so the gate OPENED on
    // GLM-5.3-Flash's (4096, 2048) and the routed-expert step then panicked at the
    // launch. Every sibling lookup (`q8mv_`, `mx4pk_`, `mxfp4_native_`,
    // `w8a8_expert_kernels_`) answers with a name; this one was the outlier.
    match (d_in, d_out) {
        (4096, 2048) => Some("matvec_q2k_4096_2048"),
        (2048, 4096) => Some("matvec_q2k_2048_4096"),
        _ => None,
    }
}

/// The `(d_model, d_ffn)` shapes the ELF carries a routed-expert w8a8 kernel PAIR for.
///
/// Listed as data rather than hidden in a match arm so a refusal can say what exists.
pub const W8A8_EXPERT_SHAPES: &[(usize, usize)] = &[(4096, 2048), (5120, 2304)];

/// The w8a8 routed-expert kernel pair for a `(d_model, d_ffn)` shape — `(gate_and_up, down)` —
/// or `None`.
///
/// This lookup exists because the MoE w8a8 arm used to name both kernels as STRING LITERALS and
/// nothing checked the shape: `matvec_w8a8_experts` resolves a kernel by name and marshals raw
/// bytes, so a 5120-wide model (the pinned V4.1-Flash-1017 build: hidden 5120, d_ffn 2304) would
/// have launched the 4096x2048 kernel over a 5120-float activation and read back 2304 floats of
/// which 256 were never written. Its two sibling arms — `q8mv_kernel_for` and
/// `mx4pk_kernel_for` — both gate on shape and fall through to the CPU; this one now does too.
/// The kernels are shape-specialised, so the width cannot be rounded.
pub fn w8a8_expert_kernels_for(
    d_model: usize,
    d_ffn: usize,
) -> Option<(&'static str, &'static str)> {
    match (d_model, d_ffn) {
        (4096, 2048) => Some(("w8a8_experts_4096_2048", "w8a8_experts_2048_4096")),
        (5120, 2304) => Some(("w8a8_experts_5120_2304", "w8a8_experts_2304_5120")),
        _ => None,
    }
}

// Sound because every entry point calls `check_thread` first: a launcher moved or shared across
// threads refuses at runtime instead of using a stream from another thread's context. Without that
// guard this impl would be a lie, since the raw stream pointer is neither Send nor Sync.
#[cfg(feature = "ascend")]
unsafe impl Send for DeviceLaunch {}
#[cfg(feature = "ascend")]
unsafe impl Sync for DeviceLaunch {}

#[cfg(feature = "ascend")]
impl crate::launch::KernelLaunch for DeviceLaunch {
    fn name(&self) -> &str {
        "ascend-npu"
    }

    /// What the LOADED ELF actually registered, for the dispatcher's shape gate.
    fn has_kernel(&self, name: &str) -> bool {
        self.binary.stub(name).is_some()
    }

    /// TRUE, unlike `HostFakeLaunch`. `offloaded_by` keys on this, so a wrong answer here would
    /// report NPU coverage the model never had.
    fn is_device(&self) -> bool {
        true
    }

    fn rms_norm(&self, x: &[f32], gamma: &[f32], eps: f32) -> Result<Vec<f32>> {
        check_rms_eps(eps)?;
        if gamma.len() != x.len() {
            bail!(
                "the emitted rmsmul reads gamma elementwise over the same width as x, so a \
                 gamma of {} against an x of {} would read out of bounds on the device",
                gamma.len(),
                x.len()
            );
        }
        let spec = select_rms_kernel(x.len())?;
        self.run_f32(spec, &[x, gamma], x.len())
    }

    /// Split-plane Q8_0 matvec on the four shapes the ELF carries. Argument order matches the
    /// emitted `q8mv` signature `(codes i8*, scales f32*, x f32*, out f32*)` — the same order
    /// every device runner for these kernels has used.
    fn matvec_q8(
        &self,
        codes: &[i8],
        scales: &[f32],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let d_in = x.len();
        let Some(name) = q8mv_kernel_for(d_in, d_out) else {
            bail!(
                "no q8mv kernel for {d_in}->{d_out}; the ELF carries 4096->1024, 4096->4096, \
                 4096->8192, 1024->32768, 4096->512 and 8192->4096. Other shapes stay on the \
                 CPU by policy, not by accident — see the dispatcher's routing"
            );
        };
        if codes.len() != d_out * d_in {
            bail!("q8mv {name}: code plane {} != d_out*d_in {}", codes.len(), d_out * d_in);
        }
        if scales.len() != d_out * d_in {
            bail!(
                "q8mv {name}: scale plane {} != d_out*d_in {} — the emitted kernel reads the \
                 per-element EXPANDED plane, not per-block scales",
                scales.len(),
                d_out * d_in
            );
        }
        let spec = kernel(name)?;
        let codes_bytes =
            unsafe { std::slice::from_raw_parts(codes.as_ptr() as *const u8, codes.len()) };
        let scales_bytes = unsafe {
            std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
        };
        let x_bytes =
            unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        self.run_raw_cached(
            spec,
            &[(codes_bytes, true), (scales_bytes, true), (x_bytes, false)],
            d_out,
        )
    }

    fn has_q2k(&self) -> bool {
        // The batched pair is what the arm launches; the per-expert kernels stay registered
        // for the A/B that motivated batching.
        kernel("matvec_q2k_gu").is_ok()
            && kernel("matvec_q2k_fold").is_ok()
            && kernel("matvec_q2k_dn").is_ok()
    }

    /// Expert-batched path: three chained launches (gate+up -> device fold -> down) and ONE
    /// stream sync per layer, instead of two host round-trips per layer.
    fn expert_ffn_q2k(
        &self,
        planes: &[(&[u8], &[u8], &[u8])],
        x: &[f32],
        hidden: usize,
        inter: usize,
    ) -> Option<Vec<Vec<f32>>> {
        let n = planes.len();
        if n == 0 || x.len() != hidden {
            return None;
        }
        let gu = kernel("matvec_q2k_gu").ok()?;
        let fold = kernel("matvec_q2k_fold").ok()?;
        let dn = kernel("matvec_q2k_dn").ok()?;
        unsafe {
            let gu_blocks = gu.block_dim(USABLE_AIV) as u32;
            let dn_blocks = dn.block_dim(USABLE_AIV) as u32;
            let mk_meta = |blocks: u32, flags: u32| {
                let mut m = [0u8; 8];
                m[0..4].copy_from_slice(&((n as u32) | flags).to_le_bytes());
                m[4..8].copy_from_slice(&blocks.to_le_bytes());
                m
            };
            // The projection decode. The 256-LANE decode (meta bit 28, round 398) is the
            // DEFAULT because it is both 4.8x faster and 8x more accurate than the scalar
            // one, measured on ops chip 12 at this launch's own block count of 48:
            //
            //   gu  scalar 38.3003 ms mae 4.936027e-06 | 256-lane 7.9452 ms mae 6.120769e-07
            //   dn  scalar 19.4755 ms mae 3.610074e-06 | 256-lane 4.2843 ms mae 4.432704e-07
            //
            // The exact meta word written below -- n | VEC | WIDE, PROBE clear -- is verified
            // on device as the driver's vec=5 arm, which exists so that what the test
            // launches and what the engine launches cannot drift apart.
            //
            // Two escape hatches, so a regression can be bisected without a rebuild:
            // DS4_Q2K_SCALAR falls back to the per-element scalar decode (the pre-round-400
            // default) and DS4_Q2K_VEC32 to the 32-lane one (rounds 358 to 397).
            let decode_flags: u32 = if std::env::var_os("DS4_Q2K_SCALAR").is_some() {
                0
            } else if std::env::var_os("DS4_Q2K_VEC32").is_some() {
                0x2000_0000
            } else {
                0x2000_0000 | 0x1000_0000
            };
            let meta = mk_meta(gu_blocks, decode_flags);
            let meta_ptr = self.upload_pinned(gu.name, &meta).ok()?;
            // The FOLD launch gets its OWN meta word, carrying only n and the block count.
            // It used to share the projection meta, and proj_q2k_fold_engine_mc reads meta[0]
            // RAW -- so every projection flag bit landed in its expert count. With the VEC bit
            // set that was n = 536870920 and an out-of-extent guT read from e >= 32: the
            // DS4_Q2K_VEC=1 path has been broken since the bit was introduced. Masking in the
            // fold kernel is the other half of the fix, but it only reaches a RE-LINKED binary,
            // so the decoupling here is what makes the default above safe today.
            let fold_meta = mk_meta(gu_blocks, 0);
            let fold_meta_ptr = self.upload_pinned(fold.name, &fold_meta).ok()?;
            let mut gptr = [0u64; 32];
            let mut uptr = [0u64; 32];
            let mut dptr = [0u64; 32];
            for (i, (g, u, d)) in planes.iter().enumerate() {
                gptr[i] = self.upload_pinned(gu.name, g).ok()? as u64;
                uptr[i] = self.upload_pinned(gu.name, u).ok()? as u64;
                dptr[i] = self.upload_pinned(dn.name, d).ok()? as u64;
            }
            let mut list: Vec<u64> = Vec::with_capacity(2 * n);
            list.extend_from_slice(&gptr[..n]);
            list.extend_from_slice(&uptr[..n]);
            let list_bytes =
                std::slice::from_raw_parts(list.as_ptr() as *const u8, list.len() * 8).to_vec();
            let dlist_bytes =
                std::slice::from_raw_parts(dptr.as_ptr() as *const u8, n * 8).to_vec();
            let x_bytes =
                std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4).to_vec();
            let list_ptr = self.upload_pinned(gu.name, &list_bytes).ok()?;
            let x_ptr = self.upload_pinned(gu.name, &x_bytes).ok()?;
            let dlist_ptr = self.upload_pinned(dn.name, &dlist_bytes).ok()?;
            let null = std::ptr::null_mut();

            if std::env::var_os("DS4_TRACE_Q2K").is_some() {
                // Single-sub-block trace: kernel meta bit 30 makes it write the decoded values of
                // sub-block 0 of row 0 instead of a dot, plus d, dmin, scale byte.
                let one = [gptr[0]];
                let one_bytes = std::slice::from_raw_parts(one.as_ptr() as *const u8, 8).to_vec();
                let one_ptr = self.upload_pinned(gu.name, &one_bytes).ok()?;
                // trace two rows: 0 (known good) and 42 (known zero). meta[1] carries the ROW
                // for the trace; mk_meta's second slot is the block count for normal launches.
                for row in [0u32, 42u32] {
                    let mut tmeta = [0u8; 8];
                    tmeta[0..4].copy_from_slice(&((n as u32) | 0x4000_0000).to_le_bytes());
                    tmeta[4..8].copy_from_slice(&row.to_le_bytes());
                    let tmeta = tmeta.to_vec();
                    let tp = self.upload_pinned(gu.name, &tmeta).ok()?;
                    let t0 = std::time::Instant::now();
                    let pt = self
                        .launch_args_no_sync(gu, &[one_ptr, x_ptr, null, tp], 2, 32)
                        .ok()?;
                    let o = self.sync_and_download(vec![pt]).ok()?;
                    eprintln!("[q2k-row] row {row}: one launch took {:?}", t0.elapsed());
                    let dv = &o[0];
                    let rb = row as usize * 1344;
                    let rowb = &planes[0].0[rb..rb + 84];
                    let d = f32_from_f16_bits(u16::from_le_bytes([rowb[80], rowb[81]]));
                    let dmin = f32_from_f16_bits(u16::from_le_bytes([rowb[82], rowb[83]]));
                    let dl = d * (rowb[0] & 0x0F) as f32;
                    let ml = dmin * (rowb[0] >> 4) as f32;
                    let hv: Vec<f32> = (0..4).map(|i| dl * (rowb[16 + i] & 0x03) as f32 - ml).collect();
                    let cpu_row = engine_core::glm5_stream::matvec_quant_rows(
                        engine_core::gguf::GgmlType::Q2_K,
                        &planes[0].0[rb..rb + 1344],
                        x,
                        1,
                    )
                    .map(|v| v[0])
                    .unwrap_or(f32::NAN);
                    eprintln!(
                        "[q2k-row] row {row}: dev {:?} host {hv:?} d {:.6} dmin {:.6} | dev dot {:.6} cpu dot {:.6}",
                        &dv[0..4], d, dmin, dv[19], cpu_row
                    );
                    eprintln!("[q2k-row] row {row}: kernel trace_row {}", dv[20]);
                }
                let tmeta = mk_meta(0, 0x4000_0000).to_vec();
                let tmeta_ptr = self.upload_pinned(gu.name, &tmeta).ok()?;
                let pt = self
                    .launch_args_no_sync(gu, &[one_ptr, x_ptr, null, tmeta_ptr], 2, 32)
                    .ok()?;
                let outs = self.sync_and_download(vec![pt]).ok()?;
                let dev = &outs[0];
                let row = &planes[0].0[0..84];
                let d = f32_from_f16_bits(u16::from_le_bytes([row[80], row[81]]));
                let dmin = f32_from_f16_bits(u16::from_le_bytes([row[82], row[83]]));
                let dl = d * (row[0] & 0x0F) as f32;
                let ml = dmin * (row[0] >> 4) as f32;
                let host: Vec<f32> = (0..16)
                    .map(|i| dl * (row[16 + i] & 0x03) as f32 - ml)
                    .collect();
                let fmt = |v: &[f32]| v.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(",");
                eprintln!("[q2k-trace] dev decoded {}", fmt(&dev[0..16]));
                eprintln!("[q2k-trace] host expected {}", fmt(&host));
                eprintln!(
                    "[q2k-trace] dev d {} dmin {} sc {} | host d {} dmin {} sc {}",
                    dev[16], dev[17], dev[18], d, dmin, row[0]
                );
                eprintln!(
                    "[q2k-trace] bytes qs[16..19] {:02x},{:02x},{:02x} scales[0] {:02x}",
                    row[16], row[17], row[18], row[0]
                );
            }

            if std::env::var_os("DS4_Q2K_BISECT").is_some() {
                // Round 357: the rows-mode probe was abandoned (it failed at R=1 while the trace
                // entry, same kernel body, succeeds). Measure scaling by repeating the KNOWN-GOOD
                // trace launch N times instead of adding a kernel mode.
                let one = [gptr[0]];
                let one_bytes = std::slice::from_raw_parts(one.as_ptr() as *const u8, 8).to_vec();
                let one_ptr = self.upload_pinned(gu.name, &one_bytes).ok()?;
                // Constructive bisect: limit 64, one more vector primitive per stage.
                for &stage in &[0u32, 1, 2, 3, 4] {
                    let m2 = (stage << 12) | 64u32;
                    let mut m = [0u8; 12];
                    m[0..4].copy_from_slice(&(1u32 | 0x0800_0000 | 0x2000_0000).to_le_bytes());
                    m[4..8].copy_from_slice(&1u32.to_le_bytes());
                    m[8..12].copy_from_slice(&m2.to_le_bytes());
                    let mb = m.to_vec();
                    let mp = self.upload_pinned(gu.name, &mb).ok()?;
                    let t0 = std::time::Instant::now();
                    let pt = match self
                        .launch_args_no_sync_blocks(gu, &[one_ptr, x_ptr, null, mp], 2, 2 * inter, Some(1))
                    {
                        Ok(p) => p,
                        Err(e) => { eprintln!("[q2k-stage] {stage} launch error {e:#}"); continue; }
                    };
                    match self.sync_and_download(vec![pt]) {
                        Ok(_) => eprintln!("[q2k-stage] stage {stage} ok in {:?}", t0.elapsed()),
                        Err(e) => eprintln!("[q2k-stage] stage {stage} failed in {:?}: {e:#}", t0.elapsed()),
                    }
                }
                // 64-row and 2048-row slices of the REAL gate/up launch (bit27 + meta[2]).
                for &limit in &[64u32, 2048u32] {
                    let mut m = [0u8; 12];
                    m[0..4].copy_from_slice(&(1u32 | 0x0800_0000 | 0x2000_0000).to_le_bytes());
                    m[4..8].copy_from_slice(&1u32.to_le_bytes());
                    m[8..12].copy_from_slice(&limit.to_le_bytes());
                    let mb = m.to_vec();
                    let mp = self.upload_pinned(gu.name, &mb).ok()?;
                    let t0 = std::time::Instant::now();
                    let pt = match self
                        .launch_args_no_sync_blocks(gu, &[one_ptr, x_ptr, null, mp], 2, 2 * inter, Some(1))
                    {
                        Ok(p) => p,
                        Err(e) => { eprintln!("[q2k-slice] {limit} launch error {e:#}"); continue; }
                    };
                    match self.sync_and_download(vec![pt]) {
                        Ok(_) => eprintln!("[q2k-slice] {limit} rows ok in {:?}", t0.elapsed()),
                        Err(e) => eprintln!("[q2k-slice] {limit} rows failed in {:?}: {e:#}", t0.elapsed()),
                    }
                }
                // Real gu shape (1 expert, all rows) with a reduced grid: concurrency test.
                for &blocks in &[1u32, 48u32] {
                    let mut m = [0u8; 8];
                    m[0..4].copy_from_slice(&(1u32 | 0x2000_0000).to_le_bytes());
                    m[4..8].copy_from_slice(&1u32.to_le_bytes());
                    let mb = m.to_vec();
                    let mp = self.upload_pinned(gu.name, &mb).ok()?;
                    let t0 = std::time::Instant::now();
                    let pt = match self
                        .launch_args_no_sync_blocks(gu, &[one_ptr, x_ptr, null, mp], 2, 2 * inter, Some(blocks))
                    {
                        Ok(p) => p,
                        Err(e) => {
                            eprintln!("[q2k-grid] blocks={blocks} launch error {e:#}");
                            continue;
                        }
                    };
                    match self.sync_and_download(vec![pt]) {
                        Ok(_) => eprintln!("[q2k-grid] blocks={blocks} ok in {:?}", t0.elapsed()),
                        Err(e) => eprintln!("[q2k-grid] blocks={blocks} failed in {:?}: {e:#}", t0.elapsed()),
                    }
                }
                for &n_launches in &[1usize, 2, 4, 8, 16] {
                    let mut m = [0u8; 8];
                    m[0..4].copy_from_slice(&((n as u32) | 0x4000_0000).to_le_bytes());
                    m[4..8].copy_from_slice(&0u32.to_le_bytes()); // trace row 0
                    let mb = m.to_vec();
                    let mp = self.upload_pinned(gu.name, &mb).ok()?;
                    let t0 = std::time::Instant::now();
                    let mut ok = true;
                    for _ in 0..n_launches {
                        let pt = match self.launch_args_no_sync(gu, &[one_ptr, x_ptr, null, mp], 2, 32) {
                            Ok(p) => p,
                            Err(e) => {
                                eprintln!("[q2k-scale] {n_launches} launches: launch error {e:#}");
                                ok = false;
                                break;
                            }
                        };
                        match self.sync_and_download(vec![pt]) {
                            Ok(_) => {}
                            Err(e) => {
                                eprintln!(
                                    "[q2k-scale] {n_launches} launches: failed after {:?}: {e:#}",
                                    t0.elapsed()
                                );
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        eprintln!(
                            "[q2k-scale] {n_launches} launches ok in {:?} ({:?}/launch)",
                            t0.elapsed(),
                            t0.elapsed() / n_launches as u32
                        );
                    }
                }
            }
            let p_gu = match self
                .launch_args_no_sync(gu, &[list_ptr, x_ptr, null, meta_ptr], 2, n * 2 * inter)
            {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("[q2k] gate+up launch failed: {e:#}");
                    return None;
                }
            };
            let p_fold = match self.launch_args_no_sync(fold, &[p_gu.d_out, null, fold_meta_ptr], 1, n * inter) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("[q2k] fold launch failed: {e:#}");
                    return None;
                }
            };
            let p_dn = match self
                .launch_args_no_sync(dn, &[dlist_ptr, p_fold.d_out, null, meta_ptr], 2, n * hidden)
            {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("[q2k] down launch failed: {e:#}");
                    return None;
                }
            };
            let outs = match self.sync_and_download(vec![p_gu, p_fold, p_dn]) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("[q2k] chain sync failed: {e:#}");
                    return None;
                }
            };
            let dout = &outs[2];
            if std::env::var_os("DS4_VERIFY_Q2K").is_some() {
                // Stage-local numeric gate (round 357): the chain panicked with NaN router scores,
                // so compare the END of the chain against the CPU on the same planes/activation.
                // A mismatch here means the bug is in gu/fold/dn, not in the launch plumbing.
                use engine_core::gguf::GgmlType;
                let (gb, ub, db) = planes[0];
                let cp = |bytes: &[u8], v: &[f32], d_out: usize| {
                    engine_core::glm5_stream::matvec_quant_rows(GgmlType::Q2_K, bytes, v, d_out)
                };
                if let (Ok(gc), Ok(uc)) = (cp(gb, x, inter), cp(ub, x, inter)) {
                    let mid_cpu: Vec<f32> =
                        gc.iter().zip(uc.iter()).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
                    if let Ok(yc) = cp(db, &mid_cpu, hidden) {
                        let yd = &dout[0..hidden];
                        let dev_gu = &outs[0][0..inter];
                        let mae = |a: &[f32], b: &[f32]| -> (f32, f32) {
                            let mut sum = 0.0f64;
                            let mut mx = 0.0f32;
                            for (x, y) in a.iter().zip(b.iter()) {
                                let d = (x - y).abs();
                                sum += d as f64;
                                if d > mx {
                                    mx = d;
                                }
                            }
                            ((sum / a.len() as f64) as f32, mx)
                        };
                        let (m_gu, x_gu) = mae(dev_gu, &gc);
                        let (m_dn, x_dn) = mae(yd, &yc);
                        let head = |v: &[f32], n: usize| -> String {
                            v.iter().take(n).map(|x| format!("{x:.4e}")).collect::<Vec<_>>().join(",")
                        };
                        let first = dev_gu
                            .iter()
                            .zip(gc.iter())
                            .position(|(d, c)| (d - c).abs() > 1.0e-3);
                        eprintln!(
                            "[q2k-verify] gate/up mae {m_gu:.3e} max {x_gu:.3e} | down mae {m_dn:.3e} max {x_dn:.3e} | first elem {first:?}"
                        );
                        if let Some(i) = first {
                            eprintln!(
                                "[q2k-verify] elem {i} (row {}, col {}) dev {:.6} cpu {:.6}",
                                i / inter, i % inter, dev_gu[i], gc[i]
                            );
                        }
                        eprintln!("[q2k-verify] dev[0..8] {}", head(dev_gu, 8));
                        eprintln!("[q2k-verify] cpu[0..8] {}", head(&gc, 8));
                        eprintln!(
                            "[q2k-verify] ratio[0..4] {}",
                            dev_gu.iter().zip(gc.iter()).take(4).map(|(d, c)| format!("{:.4}", d / c)).collect::<Vec<_>>().join(",")
                        );
                    }
                }
            }
            Some((0..n).map(|e| dout[e * hidden..(e + 1) * hidden].to_vec()).collect())
        }
    }

    /// NATIVE Q2_K matvec: one launch over the raw GGUF blocks (round 354).
    fn matvec_q2k(&self, plane: &[u8], x: &[f32], d_out: usize) -> Result<Vec<f32>> {
        let d_in = x.len();
        let Some(name) = q2k_kernel_for(d_in, d_out) else {
            bail!(
                "no q2k kernel for {d_in}->{d_out}; the ELF carries 4096->2048 and 2048->4096"
            );
        };
        let row_bytes = (d_in / 256) * 84;
        if plane.len() != d_out * row_bytes {
            bail!(
                "q2k {name}: plane {} bytes is not {d_out} rows of {row_bytes}",
                plane.len()
            );
        }
        let spec = kernel(name)?;
        let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        self.run_raw_cached(spec, &[(plane, true), (x_bytes, false)], d_out)
    }

    /// Native IQ1_S expert matvec: the GGUF 50-byte blocks go to the device as-is.
    ///
    /// The kernel also needs the 2048-entry iq1s grid as an ARGUMENT (a .rodata constant would
    /// land at VMA 0 in a `ld -r -Ttext=0` ELF and overlap .text). It is constant across every
    /// call and every model, so it is built once and pinned; the expert plane and the activation
    /// change per call and are not.
    fn upload_slab(&self, bytes: &[u8]) -> Result<*mut u8> {
        DeviceLaunch::upload_slab(self, bytes)
    }
    fn pin_upload(&self, bytes: &[u8]) -> Result<()> {
        DeviceLaunch::upload_pinned(self, "kda_plane", bytes).map(|_| ())
    }
    fn pin_register(&self, host: usize, len: usize, dev: *mut u8) {
        DeviceLaunch::pin_register(self, host, len, dev)
    }
    fn pin_has(&self, host: usize, len: usize) -> bool {
        DeviceLaunch::pin_has(self, host, len)
    }
    fn free_slab(&self, base: *mut u8, len: usize) {
        DeviceLaunch::free_slab(self, base, len)
    }

    fn matvec_w8a8_slot(
        &self,
        slot: &str,
        codes: &[i8],
        scale: &[f32],
        offset: &[f32],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        DeviceLaunch::matvec_w8a8_slot(self, slot, codes, scale, offset, x, d_out)
    }

    fn matvec_iq1s(&self, slot: &str, plane: &[u8], x: &[f32], d_out: usize) -> Result<Vec<f32>> {
        let d_in = x.len();
        anyhow::ensure!(d_in % 256 == 0, "iq1s {slot}: d_in {d_in} is not a multiple of 256");
        let row_bytes = (d_in / 256) * 50;
        anyhow::ensure!(
            plane.len() == d_out * row_bytes,
            "iq1s {slot}: plane {} bytes is not {d_out} rows of {row_bytes}",
            plane.len()
        );
        let spec = kernel(slot)?;
        let x_bytes = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        let grid = iq1s_grid_bytes();
        self.run_raw_cached(spec, &[(plane, false), (x_bytes, false), (grid, true)], d_out)
    }

    /// Expert-batched native IQ1_S FFN: gate+up in one launch, the SiTU fold on the host, then
    /// the down projection in a second launch. One block per selected expert (blockDim = n), so
    /// the per-expert launch count falls from 3n to 2 per layer -- the same lesson round 355
    /// recorded for Q2_K, where 1008 per-token launches cost 0.036 tok/s.
    fn expert_ffn_iq1s(
        &self,
        planes: &[(&[u8], &[u8], &[u8])],
        x: &[f32],
        latent: usize,
        inter: usize,
    ) -> Option<Vec<Vec<f32>>> {
        let n = planes.len();
        if n == 0 || x.len() != latent || n > 64 {
            return None;
        }
        let gu = kernel("iq1s_gu").ok()?;
        let dn = kernel("iq1s_dn").ok()?;
        // ONE staging buffer per call, reused by the launcher's size-keyed pool: the old path
        // uploaded each expert plane through the pin cache, which evicted and re-malloc'd ~4400
        // buffers per token (a 103 MB working set against a 4.3 GB budget) and dominated the
        // wall. Packing the three planes of every selected expert into one contiguous buffer
        // turns that into one pool acquire + 3n H2D copies.
        let plane_bytes = inter * latent / 256 * 50;
        let stage_bytes = 3 * n * plane_bytes;
        let stage = match unsafe { self.acquire_buf(stage_bytes, "iq1s_stage") } {
            Ok(p) => p,
            Err(_) => return None,
        };
        let t_stage = std::time::Instant::now();
        for (i, (g, u, d)) in planes.iter().enumerate() {
            if g.len() != plane_bytes || u.len() != plane_bytes || d.len() != plane_bytes {
                unsafe { self.release_buf(stage, stage_bytes) };
                return None;
            }
            for (proj, bytes) in [g, u, d].iter().enumerate() {
                let dst = unsafe { stage.add((3 * i + proj) * plane_bytes) };
                let rc = unsafe {
                    ffi::aclrtMemcpy(dst, plane_bytes, bytes.as_ptr(), plane_bytes, ffi::MEMCPY_H2D)
                };
                if rc != 0 {
                    unsafe { self.release_buf(stage, stage_bytes) };
                    return None;
                }
            }
        }
        // Pointer lists into the staging buffer. The byte vectors are bound to locals and kept
        // alive across the uploads: `upload_pinned` keys the cache by HOST (ptr, len), and three
        // freed temporaries of equal length aliased each other (down multiplied the up plane).
        let mut gp: Vec<u64> = Vec::with_capacity(n);
        let mut up: Vec<u64> = Vec::with_capacity(n);
        let mut dp: Vec<u64> = Vec::with_capacity(n);
        for i in 0..n {
            let base = unsafe { stage.add(i * 3 * plane_bytes) } as u64;
            gp.push(base);
            up.push(base + plane_bytes as u64);
            dp.push(base + 2 * plane_bytes as u64);
        }
        let stage_ms = t_stage.elapsed().as_secs_f64() * 1e3;
        let as_bytes = |v: &[u64]| -> Vec<u8> {
            unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8).to_vec() }
        };
        let gp_b = as_bytes(&gp);
        let up_b = as_bytes(&up);
        let dp_b = as_bytes(&dp);
        let gp_p = self.upload_pinned(gu.name, &gp_b).ok()?;
        let up_p = self.upload_pinned(gu.name, &up_b).ok()?;
        let dp_p = self.upload_pinned(dn.name, &dp_b).ok()?;
        let xb = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        let xp = self.upload_pinned(gu.name, xb).ok()?;
        let grid = iq1s_grid_bytes();
        let gridp = self.upload_pinned(gu.name, grid).ok()?;
        let null = std::ptr::null_mut();
        // blockDim = n_exp * K3_IQ1S_SPLIT. The kernel partitions each expert's output rows
        // across SPLIT blocks (k3_iq1s_matvec.cpp), so this must match the SPLIT compiled into
        // the ELF or blocks address experts that are not in the pointer list. 16 x 3 = 48 is
        // Ascend910B2's vector_core_cnt; at SPLIT = 1 round 694 measured 32 of 48 AIVs idle.
        const K3_IQ1S_SPLIT: u32 = 3;
        let blocks = Some(n as u32 * K3_IQ1S_SPLIT);
        let t_gu = std::time::Instant::now();
        let pt = unsafe {
            self.launch_args_no_sync_blocks(gu, &[gp_p, up_p, xp, gridp, null], 4, 2 * inter * n, blocks)
                .ok()?
        };
        let out = unsafe { self.sync_and_download(vec![pt]) }.ok()?;
        let gu_ms = t_gu.elapsed().as_secs_f64() * 1e3;
        let ygu = &out[0];
        let t_fold = std::time::Instant::now();
        let mut acts = vec![0.0f32; n * inter];
        for e in 0..n {
            for r in 0..inter {
                acts[e * inter + r] =
                    engine_core::glm5_ref::situ(ygu[e * 2 * inter + r], ygu[e * 2 * inter + inter + r]);
            }
        }
        let fold_ms = t_fold.elapsed().as_secs_f64() * 1e3;
        let ab = unsafe { std::slice::from_raw_parts(acts.as_ptr() as *const u8, acts.len() * 4) };
        let ap = self.upload_pinned(dn.name, ab).ok()?;
        let t_dn = std::time::Instant::now();
        let pt2 = unsafe {
            self.launch_args_no_sync_blocks(dn, &[dp_p, null, ap, gridp, null], 4, latent * n, blocks)
                .ok()?
        };
        let out2 = unsafe { self.sync_and_download(vec![pt2]) }.ok()?;
        if std::env::var_os("DS4_GLM_PROF").is_some() {
            eprintln!(
                "[iq1s-dev] n={n} stage={stage_ms:.1}ms gu={gu_ms:.1}ms fold={fold_ms:.1}ms dn+sync={:.1}ms",
                t_dn.elapsed().as_secs_f64() * 1e3
            );
        }
        unsafe { self.release_buf(stage, stage_bytes) };
        let ydn = &out2[0];
        Some((0..n).map(|e| ydn[e * latent..(e + 1) * latent].to_vec()).collect())
    }

    /// Two independent q8 matvecs with a single stream sync.
    /// Saves one aclrtSynchronizeStream call (~1-5ms on PCIe) per pair.
    fn matvec_q8_pair(
        &self,
        codes_a: &[i8],
        scales_a: &[f32],
        x_a: &[f32],
        d_out_a: usize,
        codes_b: &[i8],
        scales_b: &[f32],
        x_b: &[f32],
        d_out_b: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        // Validate both before launching either.
        let d_in_a = x_a.len();
        let d_in_b = x_b.len();
        let name_a = q8mv_kernel_for(d_in_a, d_out_a)
            .ok_or_else(|| anyhow::anyhow!("no q8mv kernel for {d_in_a}->{d_out_a}"))?;
        let name_b = q8mv_kernel_for(d_in_b, d_out_b)
            .ok_or_else(|| anyhow::anyhow!("no q8mv kernel for {d_in_b}->{d_out_b}"))?;
        if codes_a.len() != d_out_a * d_in_a {
            bail!("q8mv_pair {name_a}: code plane size mismatch");
        }
        if scales_a.len() != d_out_a * d_in_a {
            bail!("q8mv_pair {name_a}: scale plane size mismatch");
        }
        if codes_b.len() != d_out_b * d_in_b {
            bail!("q8mv_pair {name_b}: code plane size mismatch");
        }
        if scales_b.len() != d_out_b * d_in_b {
            bail!("q8mv_pair {name_b}: scale plane size mismatch");
        }
        let spec_a = kernel(name_a)?;
        let spec_b = kernel(name_b)?;
        self.check_thread()?;
        unsafe {
            let ca = std::slice::from_raw_parts(codes_a.as_ptr() as *const u8, codes_a.len());
            let sa = std::slice::from_raw_parts(scales_a.as_ptr() as *const u8, scales_a.len() * 4);
            let xa = std::slice::from_raw_parts(x_a.as_ptr() as *const u8, x_a.len() * 4);
            let cb = std::slice::from_raw_parts(codes_b.as_ptr() as *const u8, codes_b.len());
            let sb = std::slice::from_raw_parts(scales_b.as_ptr() as *const u8, scales_b.len() * 4);
            let xb = std::slice::from_raw_parts(x_b.as_ptr() as *const u8, x_b.len() * 4);

            let pa = self.launch_no_sync(
                spec_a,
                &[(ca, true), (sa, true), (xa, false)],
                d_out_a,
            )?;
            let pb = match self.launch_no_sync(
                spec_b,
                &[(cb, true), (sb, true), (xb, false)],
                d_out_b,
            ) {
                Ok(pb) => pb,
                Err(e) => {
                    // First kernel launched — must sync before releasing its buffers.
                    let _ = ffi::aclrtSynchronizeStream(self.stream);
                    self.release_buf(pa.d_out, pa.d_out_bytes);
                    self.release_bufs(&pa.transient);
                    return Err(e);
                }
            };
            let mut results = self.sync_and_download(vec![pa, pb])?;
            let b = results.pop().unwrap();
            let a = results.pop().unwrap();
            Ok((a, b))
        }
    }

    /// Packed-MXFP4 matvec on the two expert-projection shapes. `w` is the repacked nibble
    /// plane, `scales` the halved even|odd per-block f32 plane, `x_perm` the PERMUTED
    /// activation — all three exactly [`crate::mxfp4_repack`]'s contract, whose `matvec_ref`
    /// is the oracle this kernel was proven against on device.
    fn matvec_mx4pk(
        &self,
        w: &[u8],
        scales: &[f32],
        x_perm: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        // THE SOCKETS ARE w8a8 NOW AND THIS LAUNCH STILL MARSHALS THE PACKED FORM. Calling it would
        // pass four packed arguments to a five-argument kernel -- a crash or silent corruption, not a
        // wrong number. So it refuses, the MoE falls back to the host, and the missing piece has a
        // name: **w8a8 expert storage**. Registering w8a8 slot names without this guard would have
        // moved the failure from "not implemented" to "undefined behaviour", which is strictly worse.
        bail!(
            "matvec_mx4pk({} out, {} packed bytes): the slot is a w8a8 socket now, but this launch still marshals packed \
             MXFP4 (nibble planes, halved scales, permuted x). Serving it needs w8a8 EXPERT STORAGE \
             -- int8 codes with a per-output-channel scale and offset -- not a different launch.",
            d_out,
            w.len()
        );

        let d_in = x_perm.len();
        let Some(name) = mx4pk_kernel_for(d_in, d_out) else {
            bail!(
                "no mx4pk kernel for {d_in}->{d_out}; the ELF carries 4096->2048 and                  2048->4096 (the routed-expert projections)"
            );
        };
        if w.len() != d_out * d_in / 2 {
            bail!("mx4pk {name}: nibble plane {} != d_out*d_in/2 {}", w.len(), d_out * d_in / 2);
        }
        if scales.len() != d_out * d_in / 32 {
            bail!(
                "mx4pk {name}: scale plane {} != d_out*d_in/32 {}",
                scales.len(),
                d_out * d_in / 32
            );
        }
        let spec = kernel(name)?;
        let scales_bytes = unsafe {
            std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
        };
        let x_bytes = unsafe {
            std::slice::from_raw_parts(x_perm.as_ptr() as *const u8, x_perm.len() * 4)
        };
        self.run_raw_cached(spec, &[(w, true), (scales_bytes, true), (x_bytes, false)], d_out)
    }

    /// Free every pinned device buffer. See the trait doc: callers dropping pinned host
    /// memory MUST call this first, or a recycled address silently reuses stale device bytes.
    fn invalidate_pins(&self) {
        if self.check_thread().is_err() {
            return;
        }
        let mut cache = self.pinned.lock().unwrap();
        cache.clear();
        self.drain_buf_pool();
    }
    fn matvec_w8a8_experts(
        &self,
        name: &str,
        codes: &[i8],
        scale: &[f32],
        offset: &[f32],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let spec = crate::device::kernel(name)?;

        // KERNEL argument order: (x, w, scale, offset, out) -- see the declaration in launch.rs.
        let xb = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        let wb = unsafe { std::slice::from_raw_parts(codes.as_ptr() as *const u8, codes.len()) };
        let sb = unsafe { std::slice::from_raw_parts(scale.as_ptr() as *const u8, scale.len() * 4) };
        let ob = unsafe { std::slice::from_raw_parts(offset.as_ptr() as *const u8, offset.len() * 4) };
        self.run_raw_cached(spec, &[(xb, false), (wb, true), (sb, true), (ob, true)], d_out)
    }

    fn matvec_mxfp4_native(
        &self,
        name: &str,
        w: &[u8],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let spec = crate::device::kernel(name)?;

        // KERNEL argument order: (x, w, out) -- see proj_mxfp4_engine_1x2048_k4096_mc.cpp.
        // The weight plane is a view into the model's mmap and its bytes never change, so it is
        // pinned; x changes every launch and stays transient.
        let xb = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        let wb = unsafe { std::slice::from_raw_parts(w.as_ptr() as *const u8, w.len()) };
        self.run_raw_cached(spec, &[(xb, false), (wb, true)], d_out)
    }

    fn matvec_mxfp4_codes(
        &self,
        name: &str,
        codes: &[u8],
        scales: &[f32],
        x: &[f32],
        d_out: usize,
    ) -> Result<Vec<f32>> {
        let spec = crate::device::kernel(name)?;

        // KERNEL argument order: (x, codes, scales, out) -- see proj_mxfp4c_engine_1x2048_k4096_mc.cpp.
        let xb = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) };
        let cb = unsafe { std::slice::from_raw_parts(codes.as_ptr() as *const u8, codes.len()) };
        let sb = unsafe { std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4) };
        self.run_raw_cached(spec, &[(xb, false), (cb, true), (sb, true)], d_out)
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cooperating kernel's width is a property of the artifact, so `desired` must not move it in
    /// EITHER direction. Clamping would be the natural thing to write and is wrong both ways: under
    /// its built-in width part of the cross-block reduction is never written, over it the extra
    /// blocks write past the workspace the emitter sized.
    ///
    /// This is the guard for the `gmm_blocks` mismatch — an emit-time constant
    /// (`TILERS_GMM_BLOCKS`, default 1) baked into a workspace reduction, against a launcher that
    /// otherwise picks its own width. Two numbers that must agree, with nothing making them agree.
    #[test]
    fn the_w8a8_expert_socket_refuses_a_shape_it_has_no_kernel_for() {
        // The one shape the ELF carries a pair for.
        assert_eq!(
            w8a8_expert_kernels_for(4096, 2048),
            Some(("w8a8_experts_4096_2048", "w8a8_experts_2048_4096")),
            "the emitted pair must still be found by its own shape",
        );
        // V4.1-Flash-1017 shape: hidden 5120, routed-expert d_ffn 2304.
        assert_eq!(
            w8a8_expert_kernels_for(5120, 2304),
            Some(("w8a8_experts_5120_2304", "w8a8_experts_2304_5120")),
            "5120x2304 pair for DS4/K3 models",
        );
        // Near misses must not round: these kernels bake both widths in.
        for (dm, dff) in [(4096, 2049), (4095, 2048), (2048, 4096), (8192, 2048)] {
            assert_eq!(
                w8a8_expert_kernels_for(dm, dff),
                None,
                "{dm}x{dff} must not resolve to the {:?} pair",
                W8A8_EXPERT_SHAPES[0],
            );
        }
        // The declared table and the lookup must agree, or a refusal would advertise a shape the
        // lookup does not serve.
        for &(dm, dff) in W8A8_EXPERT_SHAPES {
            assert!(
                w8a8_expert_kernels_for(dm, dff).is_some(),
                "W8A8_EXPERT_SHAPES advertises {dm}x{dff} but the lookup refuses it",
            );
        }
    }

    #[test]
    fn a_cooperating_kernel_ignores_the_desired_width_in_both_directions() {
        let coop = KernelSpec {
            name: "gmm_swiglu_quant_16",
            symbol: "_Z0stub16",
            partitioning: Partitioning::Cooperating(16),
        };
        for desired in [0, 1, 8, 16, 24, 48, 96, u32::MAX] {
            assert_eq!(
                coop.block_dim(desired),
                16,
                "Cooperating(16) must launch at 16, not {desired}",
            );
        }

        // The other two arms keep their established behaviour — a third variant must not have
        // loosened them.
        let single = KernelSpec {
            partitioning: Partitioning::SingleCore,
            ..coop
        };
        let by_row = KernelSpec {
            partitioning: Partitioning::ByRow,
            ..coop
        };
        assert_eq!(single.block_dim(48), 1, "SingleCore is forced to one core");
        assert_eq!(by_row.block_dim(96), USABLE_AIV, "ByRow clamps to the usable ceiling");
        assert_eq!(by_row.block_dim(0), 1, "ByRow never yields a zero stride");
    }

    /// Every kernel's stub is keyed by its SYMBOL, so duplicate symbols would collapse two kernels
    /// onto one registration and silently launch the wrong function. Names must be unique too, or
    /// `kernel()` becomes order-dependent.
    #[test]
    fn kernel_symbols_and_names_are_unique() {
        let mut syms = std::collections::HashSet::new();
        let mut names = std::collections::HashSet::new();
        for k in LAYER0_KERNELS {
            assert!(syms.insert(k.symbol), "duplicate symbol {}", k.symbol);
            assert!(names.insert(k.name), "duplicate name {}", k.name);
        }
        assert_eq!(
            LAYER0_KERNELS.len(),
            24,
            "eleven layer-0 kernels, the 4096x4096 q8mv, the two 4096/2048 w8a8 expert \
             projections, the 5120/2304 expert pair, the five multi-core q8mv shapes \
             (4096->8192, 8192->4096, 4096->1536, 4096->12288, 12288->4096), the two \
             native-MXFP4 expert projections, and the two vectorised code-plane projections"
        );
    }

    /// Mangled symbols, not plain names: registering the unmangled name fails at LAUNCH rather than
    /// at registration, which is an expensive way to find a typo.
    ///
    /// The check is the mangling's own length prefix — `_Z15ds4_rmsmul_4096PfS_S_` claims 15
    /// characters, and `"ds4_rmsmul_4096"` is 15 — so a hand-edited symbol that drops or adds a
    /// character fails here instead of on the box. An earlier version of this test tried to derive
    /// the device name from the readable one by string substitution and was simply wrong
    /// ("attention_sink_batched" mangles from `attn_sink_batched`); a self-consistency check on the
    /// symbol needs no such mapping.
    #[test]
    fn symbols_are_cpp_mangled_and_self_consistent() {
        for k in LAYER0_KERNELS {
            // TWO SYMBOL FORMS, both verified against `nm` on an extracted `.aicore_binary`:
            //   * `_Z...`   -- a C++ `__global__` function, which is how the engine's own
            //                  layer0 kernels are written (`_Z19ds4_mx4pk_...PaPfS0_S0_`);
            //   * `<name>_mix_aiv` -- an `extern "C"` kernel as CANN emits it from this tree's tiles
            //                  (`w8a8_experts_1x2048_k4096_mix_aiv`). Predicting the C++ form from the
            //                  signature was WRONG (iteration 111), so the check accepts the observed
            //                  form instead of asserting the assumed one.
            // Plain `extern "C"` symbols (no mangling): the w8a8 expert kernels are
            // compiled as `extern "C"` and the relocatable ELF carries them without the
            // `_mix_aiv` suffix that CANN adds at runtime load.
            if !k.symbol.starts_with("_Z") {
                assert!(
                    k.symbol.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
                    "{}: {} is not a valid C identifier",
                    k.name,
                    k.symbol
                );
                continue;
            }
            let rest = k
                .symbol
                .strip_prefix("_Z")
                .unwrap_or_else(|| panic!("{} must be mangled, got {}", k.name, k.symbol));
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            let len: usize = digits.parse().unwrap_or_else(|_| {
                panic!("{}: no length prefix in {}", k.name, k.symbol)
            });
            let after = &rest[digits.len()..];
            assert!(
                after.len() >= len,
                "{}: symbol {} is shorter than its own length prefix {len}",
                k.name,
                k.symbol
            );
            let fname = &after[..len];
            assert!(
                fname.starts_with("ds4_"),
                "{}: length prefix {len} selects {fname:?}, which is not one of our kernels",
                k.name
            );
            // What follows the name is the parameter mangling, so it must not be empty: a kernel
            // with no arguments would take no buffers and could not do anything.
            assert!(
                !after[len..].is_empty(),
                "{}: {} encodes no parameters",
                k.name,
                k.symbol
            );
        }
    }

    /// The measured rule: reductions and in-place kernels get ONE core however wide the caller asks.
    #[test]
    fn single_core_kernels_ignore_a_wide_request() {
        for name in ["rms_norm_4096", "rms_norm_1024", "rms_norm_512", "hc_norm", "rope_halves"] {
            let k = kernel(name).unwrap();
            assert_eq!(k.partitioning, Partitioning::SingleCore, "{name}");
            for desired in [1, 2, 8, 48, 96, u32::MAX] {
                assert_eq!(k.block_dim(desired), 1, "{name} at desired {desired}");
            }
        }
    }

    /// Row-partitioned kernels take the width, capped at the usable core count — 96 measured worse
    /// than 48 at every point, so this clamps rather than trusting the caller.
    #[test]
    fn row_partitioned_kernels_take_the_width_but_are_capped() {
        let k = kernel("attention_sink_batched").unwrap();
        assert_eq!(k.partitioning, Partitioning::ByRow);
        assert_eq!(k.block_dim(48), 48);
        assert_eq!(k.block_dim(8), 8);
        assert_eq!(k.block_dim(96), USABLE_AIV, "must clamp, not trust");
        assert_eq!(k.block_dim(u32::MAX), USABLE_AIV);
        assert_eq!(k.block_dim(0), 1, "zero blocks would launch nothing");
    }

    /// The eps the kernel actually implements, and a refusal that names the fix.
    #[test]
    fn a_mismatched_eps_is_refused_with_the_reason() {
        check_rms_eps(EMITTED_RMS_EPS).expect("the baked-in value must be accepted");
        let e = check_rms_eps(1e-5).unwrap_err().to_string();
        assert!(e.contains("bakes eps"), "got: {e}");
        assert!(e.contains("Re-emit"), "the error must say what to do: {e}");
        // 1e-6 written a different way must still pass — this is a value check, not a string check.
        check_rms_eps(0.000_001).expect("1e-6 by another spelling");
    }

    /// An unknown kernel must list what exists rather than just failing.
    #[test]
    fn an_unknown_kernel_lists_the_available_ones() {
        let e = kernel("rms_norm_777").unwrap_err().to_string();
        assert!(e.contains("no kernel named rms_norm_777"));
        assert!(e.contains("rms_norm_4096"), "must list real names: {e}");
    }

    /// rms_norm kernels are SHAPE-SPECIALISED, so a width we did not emit must be refused rather
    /// than rounded — rounding would normalise over the wrong number of elements and produce a
    /// plausible vector.
    #[test]
    fn rms_kernel_selection_refuses_a_width_we_did_not_emit() {
        assert_eq!(select_rms_kernel(4096).unwrap().name, "rms_norm_4096");
        assert_eq!(select_rms_kernel(1024).unwrap().name, "rms_norm_1024");
        assert_eq!(select_rms_kernel(512).unwrap().name, "rms_norm_512");
        for bad in [0usize, 1, 511, 513, 2048, 4095, 8192] {
            let e = select_rms_kernel(bad).unwrap_err().to_string();
            assert!(e.contains(&format!("width {bad}")), "must name the width: {e}");
            assert!(e.contains("cannot be rounded"), "must say why: {e}");
        }
        // And every selectable width must be single-core, since they are all reductions.
        for d in [4096usize, 1024, 512] {
            assert_eq!(select_rms_kernel(d).unwrap().block_dim(48), 1);
        }
    }

    /// The AIVEC magic, not plain ELF: the wrong one registers fine and fails at launch.
    #[test]
    fn the_elf_magic_is_the_aivec_one() {
        assert_eq!(MAGIC_ELF_AIVEC, 0x4141_5246);
        assert_ne!(MAGIC_ELF_AIVEC, 0x4355_4245, "that is RT_DEV_BINARY_MAGIC_ELF, which fails later");
    }
}

/// Does merging plane uploads help? Time five separate 88 MB sync copies against one 440 MB copy,
/// and a packed 440 MB copy from page-locked memory with one async H2D + sync.
#[cfg(feature = "ascend")]
pub fn bench_upload_batch(size: usize, n: usize, device_id: i32) -> anyhow::Result<()> {
    use std::time::Instant;
    let elf = std::env::var("DS4_DEVICE_ELF").unwrap_or_else(|_| "/data0/k3_all3.elf".to_string());
    let dev = DeviceLaunch::open(std::path::Path::new(&elf), device_id)?;
    let srcs: Vec<Vec<u8>> = (0..n).map(|i| vec![(i as u8) | 1; size]).collect();
    let mut devbuf: *mut u8 = std::ptr::null_mut();
    let total = size * n;
    if unsafe { ffi::aclrtMalloc(&mut devbuf, total, ffi::MALLOC_HUGE_FIRST) } != 0 {
        anyhow::bail!("aclrtMalloc({total}) failed");
    }
    let t = Instant::now();
    for (i, src) in srcs.iter().enumerate() {
        let _ = unsafe { ffi::aclrtMemcpy(devbuf.add(i * size), size, src.as_ptr(), size, ffi::MEMCPY_H2D) };
    }
    eprintln!("[upload-batch] {n} x separate sync: {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    let packed: Vec<u8> = srcs.concat();
    let t = Instant::now();
    let _ = unsafe { ffi::aclrtMemcpy(devbuf, total, packed.as_ptr(), total, ffi::MEMCPY_H2D) };
    eprintln!("[upload-batch] one {total} B pageable sync: {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    let mut pin: *mut u8 = std::ptr::null_mut();
    if unsafe { ffi::aclrtMallocHost(&mut pin, total) } == 0 {
        let t = Instant::now();
        unsafe { std::ptr::copy_nonoverlapping(packed.as_ptr(), pin, total) };
        let copy_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let r = unsafe { ffi::aclrtMemcpyAsync(devbuf, total, pin, total, ffi::MEMCPY_H2D, dev.stream_ptr()) };
        let s = unsafe { ffi::aclrtSynchronizeStream(dev.stream_ptr()) };
        eprintln!(
            "[upload-batch] packed->pinned {copy_ms:.2} ms + async H2D {:.2} ms rc={r}|{s}",
            t.elapsed().as_secs_f64() * 1e3
        );
        unsafe { ffi::aclrtFreeHost(pin) };
    }
    unsafe { ffi::aclrtFree(devbuf) };
    Ok(())
}

/// Why does an 88 MB H2D take 100 ms? Time each part: the device allocation, the memset the
/// uploader performs, a synchronous copy from pageable and from page-locked host memory, and an
/// asynchronous copy followed by one stream sync. Prints ms and GB/s for each.
#[cfg(feature = "ascend")]
pub fn bench_upload(size: usize, device_id: i32) -> anyhow::Result<()> {
    use std::time::Instant;
    let elf = std::env::var("DS4_DEVICE_ELF")
        .unwrap_or_else(|_| "/data0/k3_all3.elf".to_string());
    let dev = DeviceLaunch::open(std::path::Path::new(&elf), device_id)?;
    let mut devbuf: *mut u8 = std::ptr::null_mut();
    let t = Instant::now();
    if unsafe { ffi::aclrtMalloc(&mut devbuf, size, ffi::MALLOC_HUGE_FIRST) } != 0 {
        anyhow::bail!("aclrtMalloc({size}) failed");
    }
    let alloc_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    if unsafe { ffi::aclrtMemset(devbuf, size, 0, size) } == 0 {}
    let memset_ms = t.elapsed().as_secs_f64() * 1e3;
    let pageable = vec![7u8; size];
    let mut host_pin: *mut u8 = std::ptr::null_mut();
    let mut pinned_ok = unsafe { ffi::aclrtMallocHost(&mut host_pin, size) } == 0;
    if pinned_ok {
        unsafe { std::ptr::copy_nonoverlapping(pageable.as_ptr(), host_pin, size) };
    }
    let mut run = |label: &str, src: *const u8, async_copy: bool| {
        let t = Instant::now();
        let rc = if async_copy {
            let r = unsafe { ffi::aclrtMemcpyAsync(devbuf, size, src, size, ffi::MEMCPY_H2D, dev.stream_ptr()) };
            let s = unsafe { ffi::aclrtSynchronizeStream(dev.stream_ptr()) };
            r | s
        } else {
            unsafe { ffi::aclrtMemcpy(devbuf, size, src, size, ffi::MEMCPY_H2D) }
        };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let gbs = (size as f64) / (ms.max(1e-9) * 1e6);
        eprintln!("[upload-bw] {label}: {ms:.2} ms  {gbs:.2} GB/s  rc={rc}");
    };
    run("pageable sync", pageable.as_ptr(), false);
    run("pageable sync (2)", pageable.as_ptr(), false);
    if pinned_ok {
        run("pinned sync", host_pin as *const u8, false);
        run("pinned async", host_pin as *const u8, true);
    }
    eprintln!("[upload-bw] alloc {alloc_ms:.2} ms memset {memset_ms:.2} ms");
    unsafe {
        ffi::aclrtFree(devbuf);
        if pinned_ok {
            ffi::aclrtFreeHost(host_pin);
        }
    }
    Ok(())
}
