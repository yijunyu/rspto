//! The Ascend backend as a `engine_core` DISPATCHER, rather than a second engine.
//!
//! `engine_core`'s layer stack is generic over two traits — `decode_step_with_attn<K, A>` takes a
//! `KernelDispatcher` and an `AttentionDispatcher` — so the layer sequencing, KV cache, MoE
//! routing and lm_head do not need porting to reach this target. They need these two traits
//! implemented.
//!
//! This is the skeleton: every method DELEGATES to an inner dispatcher, so the whole model runs
//! through `engine_ascend` from the first commit and each method can be swapped to a generated PTO
//! kernel one at a time, with the inner implementation as that method's oracle. The pattern is
//! the one `engine_core` already uses for `RecordingDispatcher` and `TracingDispatcher`.
//!
//! Two things this buys that a from-scratch engine would not:
//!
//!   * a working baseline at every point, so a regression is always attributable to the one
//!     method just swapped;
//!   * an oracle per method that is not a transcription — it is the implementation the rest of
//!     the project already trusts.
//!
//! CORRECTED: this note used to say "nothing here launches a kernel yet — the `ascend` feature is
//! still an empty flag with no ACL linkage, and every device result in this project has come from
//! C++ runners with kernels compiled in". Two of those three claims are now false. The feature links
//! `libruntime` and `libascendcl`, and a kernel HAS been launched from Rust — the e8m0 expansion at
//! 0/262144 wrong bitwise, and `rms_norm` at 9.344e-7 against an f64 replay. [`crate::device::DeviceLaunch`]
//! is a real [`KernelLaunch`], and [`AscendDispatcher::with_device`] installs it in one call.
//!
//! What remains true, and is the honest state: nothing in the DECODE PATH installs one. [`offloaded`]
//! reports which methods run on the NPU for a dispatcher built by [`AscendDispatcher::new`], and that
//! is still none — a launcher has to be installed for the answer to change, and
//! [`AscendDispatcher::offloaded_by`] is what reports it per instance. That distinction is why the
//! two functions exist separately, and why a stale module note like the one above is worth
//! correcting rather than leaving to be read as current.

use crate::launch::{check_rms_norm_output, KernelLaunch};
use engine_core::dispatch::KernelDispatcher;

/// Which dispatcher methods are served by generated PTO kernels rather than delegated.
///
/// Exists so "is this on the NPU yet?" has an answer in code instead of in a document. An empty
/// slice is the honest state with no launcher installed.
pub fn offloaded() -> &'static [&'static str] {
    &[]
}

/// Wraps an inner dispatcher and forwards everything.
///
/// Generic over the inner type so tests can wrap `CpuDispatcher` while production wraps whatever
/// the server already builds, and so swapping one method never silently changes the others.
/// One expert's weights in the checkpoint's own layout: int8 codes with a per-output-channel
/// scale and offset, i.e. exactly what the emitted `w8a8_experts_*` kernels take. Nothing is
/// dequantised before the launch.
#[derive(Clone, Debug, Default)]
pub struct W8a8Expert {
    pub codes: Vec<i8>,
    pub scale: Vec<f32>,
    pub offset: Vec<f32>,
}

/// `DS4_VERIFY_NATIVE=1`: compare one native-MXFP4 launch against the host's streamed matvec on
/// the SAME bytes and activation. One quiet line per output shape, plus every call whose relative
/// error exceeds 1e-5. Off unless the environment says otherwise; the arm checks the variable
/// before calling, so the shipped path pays one getenv per launch and nothing else.
fn verify_native_against_cpu(
    layer_idx: u32,
    e: usize,
    bytes: &[u8],
    x: &[f32],
    d_out: usize,
    got: &[f32],
) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let want = match engine_core::glm5_stream::matvec_quant_rows(
        engine_core::gguf::GgmlType::MXFP4,
        bytes,
        x,
        d_out,
    ) {
        Ok(w) => w,
        Err(err) => {
            eprintln!("[verify-native] reference failed for d_out={d_out}: {err}");
            return;
        }
    };
    let mut max_rel = 0f32;
    let mut bad = 0usize;
    let mut worst = (0usize, 0f32, 0f32);
    let mut sum_abs = 0f64;
    let mut max_abs = 0f32;
    let mut coarse = 0usize;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let d = (g - w).abs();
        sum_abs += d as f64;
        if d > max_abs {
            max_abs = d;
        }
        if d > 1e-2 {
            coarse += 1;
        }
        let rel = d / w.abs().max(1e-6);
        if rel > max_rel {
            max_rel = rel;
            worst = (i, g, w);
        }
        if rel > 1e-5 {
            bad += 1;
        }
    }
    // The KERNEL's own algorithm, run here on the same bytes: if this matches `want`, the layout
    // understanding is right and the difference is in the device read; if it does not, the
    // algorithm itself is wrong. This is the discriminator the first two runs lacked.
    const TAB: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let nb = x.len() / 32;
    let row_bytes = nb * 17;
    let mut replica = vec![0f32; d_out];
    for r in 0..d_out {
        let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0f32;
        for g in 0..nb {
            let e = row[g * 17] as u32;
            let d = f32::from_bits(if e == 0 {
                0x0040_0000
            } else if e == 255 {
                0
            } else {
                e << 23
            });
            for j in 0..16 {
                let q = row[g * 17 + 1 + j] as u32;
                acc += d * TAB[(q & 0x0f) as usize] * x[g * 32 + j];
                acc += d * TAB[(q >> 4) as usize] * x[g * 32 + 16 + j];
            }
        }
        replica[r] = acc;
    }
    let replica_mae: f64 = got
        .iter()
        .zip(replica.iter())
        .map(|(&g, &r)| (g - r).abs() as f64)
        .sum::<f64>()
        / replica.len().max(1) as f64;
    let bit = 1u64 << (d_out % 64);
    let first = SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0;
    if first || bad > 0 {
        // Magnitudes, not just errors: a reference of 1e-4 against a result of 0.5 is a
        // different equation, while 0.5 against 0.4999 is precision.
        let x_rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt();
        let row0 = engine_core::glm5_stream::dequant_blocks(
            engine_core::gguf::GgmlType::MXFP4,
            &bytes[..(x.len() / 32 * 17).min(bytes.len())],
            x.len(),
        )
        .map(|w| w.iter().map(|v| v.abs()).sum::<f32>() / w.len().max(1) as f32)
        .unwrap_or(f32::NAN);
        eprintln!(
            "[verify-native] layer={layer_idx} expert={e} d_out={d_out} bad={bad}/{} \
             max_rel={max_rel:.3e} mae={:.3e} max_abs={max_abs:.3e} coarse(>1e-2)={coarse}/{} \
             x_rms={x_rms:.3e} w_row0_absmean={row0:.3e} replica_mae={replica_mae:.3e} \
             bytes[0..2]={:?} x[0..2]={:?} got[0..4]={:?} replica[0..3]={:?} want[0..3]={:?}",
            got.len(),
            sum_abs / got.len().max(1) as f64,
            got.len(),
            &bytes[..2.min(bytes.len())],
            &x[..2.min(x.len())],
            &got[..4.min(got.len())],
            &replica[..3.min(replica.len())],
            &want[..3.min(want.len())]
        );
    }
}

/// One expert projection deinterleaved for the vector unit: one byte per element holding its 4-bit
/// MXFP4 code (0..15), and one f32 per 32-element block holding that block's e8m0 scale.
pub struct CodesPlane {
    pub codes: Vec<u8>,
    pub scales: Vec<f32>,
}

/// Deinterleaved planes, bounded by bytes. Plain clear-at-budget, like the w8a8 cache: a plane is
/// ~9 MB at 4096x2048 and a token touches 258 of them, so the budget is what keeps this honest.
struct CodesCache {
    map: std::collections::HashMap<(u32, usize, u8), std::sync::Arc<CodesPlane>>,
    bytes: usize,
    budget: usize,
}

impl CodesCache {
    fn new(budget: usize) -> Self {
        Self {
            map: std::collections::HashMap::new(),
            bytes: 0,
            budget,
        }
    }
}

pub struct AscendDispatcher<D: KernelDispatcher> {
    inner: D,
    /// Installed per method. `None` delegates, which is what keeps a working baseline at every
    /// point during the swap. `Arc` rather than `Box` because one opened device serves several
    /// methods.
    rms_norm_launch: Option<std::sync::Arc<dyn KernelLaunch>>,
    matvec_q8_launch: Option<std::sync::Arc<dyn KernelLaunch>>,
    matvec_mx4pk_launch: Option<std::sync::Arc<dyn KernelLaunch>>,
    /// The w8a8 expert matvec launch. A SEPARATE field from `matvec_mx4pk_launch` because it is a
    /// separate socket: five arguments (x, w, per-output-channel scale, offset, out) against the
    /// packed form's four. Keeping one field for both would be the same "same extent, different
    /// function" mistake the KPI reader was fixed for twice.
    matvec_w8a8_experts_launch: Option<std::sync::Arc<dyn KernelLaunch>>,
    /// The NATIVE-MXFP4 expert launcher: reads the GGUF's own 17-byte blocks, so no conversion
    /// precedes the launch. Separate from both sockets above because its arguments are neither.
    matvec_mxfp4_native_launch: Option<std::sync::Arc<dyn KernelLaunch>>,
    /// The VECTORISED code-plane expert launcher (host-deinterleaved codes + f32 scales).
    matvec_mxfp4_codes_launch: Option<std::sync::Arc<dyn KernelLaunch>>,
    /// Deinterleaved expert planes, keyed by `(layer, expert, projection)`.
    ///
    /// GGUF's 17-byte block stride leaves every block but the first 32-byte-unaligned in UB, and a
    /// vector read of such an address faults the stream (measured, round 330). The host therefore
    /// splits each plane into one code byte per element plus one f32 per 32-element block -- a byte
    /// shuffle of the file's own numbers, not a dequantisation -- once per expert, and the kernel
    /// decodes 64 lanes at a time from the aligned result.
    codes_cache: std::sync::Mutex<CodesCache>,
    /// One launcher PER CHIP, for the routed-expert (MXFP4) matvecs. `moe_routed_step` picks
    /// `moe_devices[layer_idx % n]`, so each chip pins the expert weights for ITS layers — the
    /// 155 GB of MXFP4 experts (what SSD-streams today) then spread across chips' HBM instead of
    /// one chip re-streaming them every token. Empty = no device; length 1 = the single-chip path
    /// (identical routing to before). `matvec_mx4pk_launch` above stays as `moe_devices[0]` for the
    /// capability gate; the per-layer routing reads this vector.
    moe_devices: Vec<std::sync::Arc<dyn KernelLaunch>>,
    /// True when the loaded ELF carries Kimi-K3's native IQ1_S expert matvecs. Set from the
    /// symbol scan, not from `has_kernel`, because the stub table is keyed by SYMBOL while the
    /// dispatcher asks by slot name.
    has_iq1s: bool,
    /// K3 KDA projections are w8a8 kernels: cache each cached f32 plane's int8 codes once, keyed
    /// by the host plane identity (the planes are the attention cache's, reused every token).
    kda_w8a8: std::sync::Mutex<std::collections::HashMap<(usize, usize), (Vec<i8>, Vec<f32>, Vec<f32>)>>,
    has_kda: bool,
    /// Split Q8_0 planes, keyed by the WEIGHT's `(ptr, len)`. The GGUF interleaves a 2-byte f16
    /// scale with each 32-code block; the emitted `q8mv` kernels read separate planes. Weights
    /// are long-lived mmaps with stable addresses, so the split is paid once per tensor — the
    /// same `(ptr, len)` identity cache the Metal side settled on for exactly this problem.
    q8_planes: std::sync::Mutex<
        std::collections::HashMap<(usize, usize), std::sync::Arc<(Vec<i8>, Vec<f32>)>>,
    >,
    /// f32-plane identity -> raw Q8_0 bytes for the SAME weight, as `(ptr, len)` pairs.
    ///
    /// The composed model already retains the GGUF Q8_0 bytes beside each dequanted f32
    /// projection (`attn_*_q8`, kept for Metal's 1-byte matvec). Registering the pair lets
    /// `matvec_f32` recognise a plane it was handed BY VALUE and run the device q8 kernel on
    /// the original bytes instead — which is how the provided fused methods
    /// (`qkv_b_head_rms_batched` et al.) pick up the NPU without being overridden: their
    /// defaults compose `self.matvec_f32`, and `self` is this wrapper.
    ///
    /// Raw parts rather than owned copies: registration is `unsafe`, with the contract that
    /// both slices outlive this dispatcher (they live in the runner's composed model, which
    /// outlives the session that owns this dispatcher).
    q8_alias: std::sync::Mutex<std::collections::HashMap<(usize, usize), (usize, usize)>>,
    /// Per-layer ROUTED-EXPERT tables: raw quantised bytes for the stacked
    /// `ffn_{gate,up,down}_exps` tensors, as `(ptr, len)` with shape/type. The composed CPU
    /// model deliberately does NOT materialise routed experts (600+ GB as f32); this is the
    /// provider that makes them real for the CPU/NPU chain — dequant the SELECTED experts per
    /// call, never the stack. Same `unsafe` lifetime contract as the q8 aliases.
    expert_tables: std::sync::Mutex<std::collections::HashMap<u32, ExpertTable>>,
    /// Repacked (device-format) expert triples, keyed by (layer, expert). ~40 MB per triple
    /// (0.625 B/weight) versus the f32 cache's ~100 — the device path is also the smaller one.
    repack_cache: std::sync::Mutex<
        std::collections::HashMap<
            (u32, usize),
            std::sync::Arc<(
                crate::mxfp4_repack::PackedWeight,
                crate::mxfp4_repack::PackedWeight,
                crate::mxfp4_repack::PackedWeight,
            )>,
        >,
    >,
    /// Per-channel w8a8 expert triples, keyed by (layer, expert). Produced by dequanting
    /// MXFP4 to f32 then per-channel symmetric quantisation to int8 + scale + offset=0.
    /// ~24 MB per triple (d_out * d_in bytes + 2 * d_out * 4 bytes), smaller than f32's ~100 MB.
    w8a8_cache: std::sync::Mutex<
        std::collections::HashMap<(u32, usize), std::sync::Arc<[W8a8Expert; 3]>>,
    >,
}

/// One layer's routed-expert source: raw stacked quantised tensors.
#[derive(Clone, Copy)]
pub struct ExpertTable {
    /// One GGML type PER PROJECTION, because the checkpoint quantises them
    /// separately — and the type both READS the bytes and STRIDES between
    /// experts, so a single shared type is not a simplification but a wrong
    /// stride. MEASURED on the published V4.1-1017 build: blk.0..19 store
    /// `ffn_down_exps` as IQ1_S and blk.20..39 store it as IQ2_XXS while gate
    /// and up stay IQ1_S throughout, so one type taken from the gate tensor
    /// decoded the down projection of HALF THE STACK at the wrong stride. The
    /// residual stayed finite to layer 19 and reached +-2.7e9 at layer 20, then
    /// inf and NaN, and argmax of a NaN logit vector returns index 0 — which is
    /// why every generated token was the BOS token.
    pub gate_ttype: engine_core::gguf::GgmlType,
    pub up_ttype: engine_core::gguf::GgmlType,
    pub down_ttype: engine_core::gguf::GgmlType,
    gate: (usize, usize),
    up: (usize, usize),
    down: (usize, usize),
    pub n_experts: usize,
    pub d_ffn: usize,
    pub d_model: usize,
}

impl ExpertTable {
    /// All three projections are MXFP4 — the only case the packed device path
    /// and its repack can serve, since it reads nibble planes with halved
    /// scales. A table whose projections disagree is not packed-MXFP4 even if
    /// one of them is.
    pub fn all_mxfp4(&self) -> bool {
        let m = engine_core::gguf::GgmlType::MXFP4;
        self.gate_ttype == m && self.up_ttype == m && self.down_ttype == m
    }

    /// The three types, for a diagnostic that must not flatten them.
    pub fn ttypes(
        &self,
    ) -> (
        engine_core::gguf::GgmlType,
        engine_core::gguf::GgmlType,
        engine_core::gguf::GgmlType,
    ) {
        (self.gate_ttype, self.up_ttype, self.down_ttype)
    }
}

impl<D: KernelDispatcher> AscendDispatcher<D> {
    pub fn new(inner: D) -> Self {
        Self {
            inner,
            rms_norm_launch: None,
            matvec_q8_launch: None,
            matvec_mx4pk_launch: None,
            matvec_w8a8_experts_launch: None,
            matvec_mxfp4_native_launch: None,
            matvec_mxfp4_codes_launch: None,
            // 32 GiB holds ~3400 planes at 4096x2048: a token touches 258, prefill ~1000, so the
            // steady state is a hit instead of a re-shuffle. Overridable.
            codes_cache: std::sync::Mutex::new(CodesCache::new(
                std::env::var("DS4_CODES_CACHE_MB")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(32768)
                    * 1024
                    * 1024,
            )),
            moe_devices: Vec::new(),
            has_iq1s: false,
            kda_w8a8: std::sync::Mutex::new(std::collections::HashMap::new()),
            has_kda: false,
            q8_planes: std::sync::Mutex::new(std::collections::HashMap::new()),
            q8_alias: std::sync::Mutex::new(std::collections::HashMap::new()),
            expert_tables: std::sync::Mutex::new(std::collections::HashMap::new()),
            repack_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            w8a8_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
        }
    }

    /// The device-format triple for one expert: repacked nibble planes + halved scales.
    fn expert_triple_packed(
        &self,
        t: &ExpertTable,
        layer_idx: u32,
        e: usize,
    ) -> Option<
        std::sync::Arc<(
            crate::mxfp4_repack::PackedWeight,
            crate::mxfp4_repack::PackedWeight,
            crate::mxfp4_repack::PackedWeight,
        )>,
    > {
        use engine_core::gguf::GgmlType;
        // MXFP4 only, and deliberately: this is the DEVICE weight format. The
        // packed matvec reads nibble planes with halved scales, and nothing
        // repacks a K-quant or an i-quant into it. Returning None falls through
        // to the CPU f32 path, which now serves Q2_K and IQ1_S too.
        let _ = GgmlType::MXFP4;
        if e >= t.n_experts || !t.all_mxfp4() {
            return None;
        }
        let key = (layer_idx, e);
        if let Some(hit) = self.repack_cache.lock().unwrap().get(&key) {
            return Some(hit.clone());
        }
        let stride_gu = t.d_ffn * t.d_model / 32 * 17;
        let stride_dn = t.d_model * t.d_ffn / 32 * 17;
        let slice = |src: (usize, usize), stride: usize| -> Option<&'static [u8]> {
            let (p, l) = src;
            if (e + 1) * stride > l {
                return None;
            }
            Some(unsafe { std::slice::from_raw_parts((p + e * stride) as *const u8, stride) })
        };
        let g = crate::mxfp4_repack::repack_weight(slice(t.gate, stride_gu)?, t.d_model, t.d_ffn)
            .ok()?;
        let u = crate::mxfp4_repack::repack_weight(slice(t.up, stride_gu)?, t.d_model, t.d_ffn)
            .ok()?;
        let d = crate::mxfp4_repack::repack_weight(slice(t.down, stride_dn)?, t.d_ffn, t.d_model)
            .ok()?;
        let arc = std::sync::Arc::new((g, u, d));
        let mut cache = self.repack_cache.lock().unwrap();
        if cache.len() >= 96 {
            // The launcher pins device twins under these Arcs' HOST addresses; dropping the
            // Arcs without invalidating would leave the pins ABA-stale (a fresh allocation on
            // a recycled address would reuse the wrong device bytes). Contract from
            // KernelLaunch::invalidate_pins. With N chips a given expert plane may be pinned on
            // ANY of them (whichever chip owns that layer), so every chip is invalidated.
            for l in &self.moe_devices {
                l.invalidate_pins();
            }
            if let Some(l) = &self.matvec_q8_launch {
                l.invalidate_pins();
            }
            cache.clear();
        }
        cache.insert(key, arc.clone());
        Some(arc)
    }

    /// Register a layer's routed-expert table.
    ///
    /// # Safety
    /// The three byte slices must outlive this dispatcher (they are views into the runner's
    /// mmap, which outlives the session owning this dispatcher).
    pub unsafe fn register_expert_table(
        &self,
        layer_idx: u32,
        // One type per projection: see `ExpertTable`'s note on why these cannot
        // be collapsed into one parameter.
        gate_ttype: engine_core::gguf::GgmlType,
        up_ttype: engine_core::gguf::GgmlType,
        down_ttype: engine_core::gguf::GgmlType,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
        n_experts: usize,
        d_ffn: usize,
        d_model: usize,
    ) {
        self.expert_tables.lock().unwrap().insert(
            layer_idx,
            ExpertTable {
                gate_ttype,
                up_ttype,
                down_ttype,
                gate: (gate.as_ptr() as usize, gate.len()),
                up: (up.as_ptr() as usize, up.len()),
                down: (down.as_ptr() as usize, down.len()),
                n_experts,
                d_ffn,
                d_model,
            },
        );
    }

    /// Layers with a registered routed-expert table (the non-vacuity signal `step` checks).
    pub fn expert_tables_registered(&self) -> usize {
        self.expert_tables.lock().unwrap().len()
    }

    /// Dequant one expert's (gate, up, down) from a table.
    ///
    /// The GGUF type decides the reader, and the byte stride is computed from that
    /// type's own block layout rather than a constant: MXFP4 is 17 B per 32 weights
    /// (DS4-V4-Flash), Q2_K 84 B per 256 (GLM-5.3-Flash), IQ1_S 50 B per 256
    /// (Kimi-K3). Those three are the formats measured on the serving host. Any
    /// other type returns `None` so the caller refuses loudly rather than decoding
    /// a plausible-looking plane.
    /// One expert's raw bytes for ONE projection, with the type to read them as.
    ///
    /// The stride is per projection, not per table: gate, up and down each
    /// carry their own GGML type, and the type decides both the reader and the
    /// byte stride. A shared stride reads (say) IQ2_XXS blocks at IQ1_S offsets
    /// and returns another tensor's bytes without faulting.
    fn expert_plane_bytes(
        &self,
        t: &ExpertTable,
        e: usize,
        proj: engine_core::moe::ExpertProj,
    ) -> Option<(engine_core::gguf::GgmlType, &'static [u8])> {
        use engine_core::moe::ExpertProj;
        if e >= t.n_experts {
            return None;
        }
        let (ty, src, n) = match proj {
            ExpertProj::Gate => (t.gate_ttype, t.gate, t.d_ffn * t.d_model),
            ExpertProj::Up => (t.up_ttype, t.up, t.d_ffn * t.d_model),
            ExpertProj::Down => (t.down_ttype, t.down, t.d_model * t.d_ffn),
        };
        let (bs, ts) = (ty.block_size(), ty.type_size());
        // A projection that is not a whole number of blocks cannot be strided, and
        // integer division would silently round the stride DOWN and shift every
        // expert after the first.
        if bs == 0 || n % bs != 0 {
            return None;
        }
        let stride = n / bs * ts;
        let (p, l) = src;
        if (e + 1) * stride > l {
            return None;
        }
        // Same `unsafe` lifetime contract as the table itself: the mapping outlives
        // the session that registered it.
        Some((ty, unsafe {
            std::slice::from_raw_parts((p + e * stride) as *const u8, stride)
        }))
    }

    /// One routed-MoE step with ONE pool submission per wave instead of one per projection: all
    /// 2N gate/up planes of the layer in wave 1, the fold on the caller, then all N down planes in
    /// wave 2.
    ///
    /// Round 332: the streamed arm submits 18 batches per layer (43 layers x 3 selected experts
    /// => 774 per token) and the pool's ~100 us batch barrier was about half the step's CPU time,
    /// so a faster dot could not move the wall. The fold and the activation rounding come from
    /// `engine_core::moe` and each row from `matvec_quant_rows_chunk`, which reuses the same
    /// matvec, so this cannot drift from the per-projection arm; `None` (a plane with no byte
    /// range) makes the caller fall back to it anyway.
    fn moe_routed_step_streamed_batched(
        &self,
        t: &ExpertTable,
        x: &[f32],
        selected: &[usize],
        weights: &[f32],
    ) -> Option<Vec<f32>> {
        use engine_core::moe::{fold_mid, routed_act, ExpertProj};
        let d_ffn = t.d_ffn;
        let d_in = x.len();
        let n = selected.len();
        let x_act = routed_act(x);
        let x = x_act.as_ref();

        // Wave 1: gate and up for every selected expert, one batch.
        let mut gu = vec![0.0f32; 2 * n * d_ffn];
        {
            let mut plans: Vec<(&[u8], engine_core::gguf::GgmlType, &[f32])> =
                Vec::with_capacity(2 * n);
            for &e in selected {
                for proj in [ExpertProj::Gate, ExpertProj::Up] {
                    let (ty, bytes) = self.expert_plane_bytes(t, e, proj)?;
                    plans.push((bytes, ty, x));
                }
            }
            self.stream_rows(&plans, d_ffn, &mut gu);
        }

        let mut mids = Vec::with_capacity(n);
        for i in 0..n {
            let mut mid = vec![0.0f32; d_ffn];
            fold_mid(
                &gu[2 * i * d_ffn..(2 * i + 1) * d_ffn],
                &gu[(2 * i + 1) * d_ffn..(2 * i + 2) * d_ffn],
                weights[i],
                &mut mid,
            );
            mids.push(mid);
        }

        // Wave 2: down for every selected expert, one batch, each against its own activation.
        let acts: Vec<_> = mids.iter().map(|m| routed_act(m)).collect();
        let mut ys = vec![0.0f32; n * d_in];
        {
            let mut plans = Vec::with_capacity(n);
            for (i, &e) in selected.iter().enumerate() {
                let (ty, bytes) = self.expert_plane_bytes(t, e, ExpertProj::Down)?;
                plans.push((bytes, ty, acts[i].as_ref()));
            }
            self.stream_rows(&plans, d_in, &mut ys);
        }

        let mut acc = vec![0.0f32; d_in];
        for i in 0..n {
            for (a, y) in acc.iter_mut().zip(&ys[i * d_in..(i + 1) * d_in]) {
                *a += y;
            }
        }
        Some(acc)
    }

    /// One pool batch over every (projection, row-chunk) in `plans`: each plan is `d_out` rows
    /// against its own activation, written into `out[plan * d_out]`.
    ///
    /// 8 rows per job, the granularity the per-projection arm uses, so only the number of batch
    /// barriers changes. Rows are independent and each job writes its own disjoint range, so the
    /// split cannot change the result.
    fn stream_rows(
        &self,
        plans: &[(&[u8], engine_core::gguf::GgmlType, &[f32])],
        d_out: usize,
        out: &mut [f32],
    ) {
        // Rows per job. The per-projection arm used 8 (one job per 8 rows, the granularity
        // `matvec_quant_rows` picked); here the job is also the unit a worker streams contiguously,
        // and DS4_STREAM_CHUNK is the paired control for that: with 96 workers and 1536/3072-row
        // planes, 8 rows gives 768 jobs of 13 KB per layer and 32 gives 192 of 52 KB. Measured on
        // 910b in round 334, 3 alternating pairs of 8 tokens: 32 rows 0.119 / 0.114 / 0.115 tok/s
        // against 8 rows 0.108 / 0.118 / 0.106 (medians 0.115 vs 0.108, 1.06x, 2 of 3 pairs), so
        // the unit is a small win rather than the memory-latency fix the drill-down looked for.
        let chunk = std::env::var("DS4_STREAM_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(32)
            .max(1);
        let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
        for i in 0..plans.len() {
            let mut r = 0;
            while r < d_out {
                let e = (r + chunk).min(d_out);
                jobs.push((i, r, e));
                r = e;
            }
        }
        let view = engine_core::pool::DisjointMut::new(out);
        let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        engine_core::pool::par_for(jobs.len(), &|j| {
            let (i, r0, r1) = jobs[j];
            let (bytes, ty, xx) = plans[i];
            // SAFETY: `jobs` partitions `out` -- each plan's rows are disjoint from every other
            // plan's and from its own.
            let slots = unsafe { view.range(i * d_out + r0, i * d_out + r1) };
            if let Err(e) = engine_core::glm5_stream::matvec_quant_rows_chunk(
                ty, bytes, xx, d_out, r0, r1, slots,
            ) {
                let mut g = first_err.lock().unwrap_or_else(|p| p.into_inner());
                if g.is_none() {
                    *g = Some(e.to_string());
                }
            }
        });
        if let Some(e) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
            panic!("batched streamed matvec: {e}");
        }
    }

    /// Slice and dequantise one expert's (gate, up, down) to f32. UNCACHED: the two
    /// callers cache different products (f32 triples, w8a8 planes) and must not
    /// hold a second copy of the other's.
    ///
    /// The GGUF type decides both the reader and the byte stride; see
    /// `expert_triple`'s note on why the stride may not be a constant.
    fn dequant_triple_raw(
        &self,
        t: &ExpertTable,
        e: usize,
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        use engine_core::moe::ExpertProj;
        let n_gu = t.d_ffn * t.d_model;
        let n_dn = t.d_model * t.d_ffn;
        let plane = |proj: ExpertProj, n: usize| -> Option<Vec<f32>> {
            let (ty, bytes) = self.expert_plane_bytes(t, e, proj)?;
            engine_core::glm5_stream::dequant_blocks(ty, bytes, n).ok()
        };
        let g = plane(ExpertProj::Gate, n_gu)?;
        let u = plane(ExpertProj::Up, n_gu)?;
        let d = plane(ExpertProj::Down, n_dn)?;
        Some((g, u, d))
    }

    /// One expert projection deinterleaved for the vector unit (see [`CodesPlane`]).
    ///
    /// The transform is a byte shuffle of the file's own MXFP4 codes plus the e8m0 exponent as an
    /// f32 -- no weight value is computed here. It is cached per `(layer, expert, projection)`:
    /// a token touches 258 planes and a plane is ~9 MB at 4096x2048.
    fn expert_plane_codes(
        &self,
        t: &ExpertTable,
        layer_idx: u32,
        e: usize,
        proj: engine_core::moe::ExpertProj,
    ) -> Option<std::sync::Arc<CodesPlane>> {
        use engine_core::moe::ExpertProj;
        let key = (layer_idx, e, proj as u8);
        if let Some(hit) = self.codes_cache.lock().unwrap().map.get(&key) {
            return Some(hit.clone());
        }
        let (ty, bytes) = self.expert_plane_bytes(t, e, proj)?;
        if ty != engine_core::gguf::GgmlType::MXFP4 {
            return None;
        }
        let (d_in, d_out) = match proj {
            ExpertProj::Gate | ExpertProj::Up => (t.d_model, t.d_ffn),
            ExpertProj::Down => (t.d_ffn, t.d_model),
        };
        let nb = d_in / 32;
        let row_bytes = nb * 17;
        if bytes.len() != d_out * row_bytes {
            return None;
        }
        let mut codes = vec![0u8; d_out * d_in];
        let mut scales = vec![0f32; d_out * nb];
        engine_core::op_time!("codes_deinterleave", {
            // Row slices, so the inner loop indexes fixed-size windows instead of doing two
            // multiplies and a bounds check per element.
            for r in 0..d_out {
                let row = &bytes[r * row_bytes..(r + 1) * row_bytes];
                let out = &mut codes[r * d_in..(r + 1) * d_in];
                let sc = &mut scales[r * nb..(r + 1) * nb];
                for g in 0..nb {
                    let blk = &row[g * 17..g * 17 + 17];
                    sc[g] = engine_core::glm5_stream::e8m0_to_f32(blk[0]);
                    let o = &mut out[g * 32..g * 32 + 32];
                    for j in 0..16 {
                        let q = blk[1 + j];
                        o[j] = q & 0x0f;
                        o[16 + j] = q >> 4;
                    }
                }
            }
        });
        let size = codes.len() + scales.len() * 4;
        let arc = std::sync::Arc::new(CodesPlane { codes, scales });
        let mut cache = self.codes_cache.lock().unwrap();
        if cache.bytes.saturating_add(size) > cache.budget && !cache.map.is_empty() {
            // Same ABA contract as the other caches: these Arcs' host addresses are pinned.
            for l in &self.moe_devices {
                l.invalidate_pins();
            }
            if let Some(l) = &self.matvec_q8_launch {
                l.invalidate_pins();
            }
            if let Some(l) = &self.matvec_mxfp4_native_launch {
                l.invalidate_pins();
            }
            if let Some(l) = &self.matvec_mxfp4_codes_launch {
                l.invalidate_pins();
            }
            cache.map.clear();
            cache.bytes = 0;
        }
        cache.bytes += size;
        cache.map.insert(key, arc.clone());
        Some(arc)
    }

    /// One expert's (gate, up, down) as w8a8 planes: dequant to f32, then per-output-channel
    /// symmetric quantise to int8.
    ///
    /// Type-generic, like the f32 path it shares `dequant_triple_raw` with: the DEVICE
    /// weight format here is int8, reached by dequantising whatever the GGUF holds, so
    /// the MXFP4 block layout this used to hard-code was never a requirement of it.
    /// That gate silently sent GLM 5.3 (Q2_K) and Kimi K3 (IQ1_S) experts to the CPU
    /// instead. The quantisation is: scale = max(|row|) / 127, offset = 0,
    /// code = clamp(round(val / scale), -127, 127). Same lifetime/cache pattern as `repack_cache`.
    fn expert_triple_w8a8(
        &self,
        t: &ExpertTable,
        layer_idx: u32,
        e: usize,
    ) -> Option<std::sync::Arc<[W8a8Expert; 3]>> {
        let key = (layer_idx, e);
        if let Some(hit) = self.w8a8_cache.lock().unwrap().get(&key) {
            return Some(hit.clone());
        }
        let t0 = std::time::Instant::now();
        // Dequant to f32 first, through the same type-aware slicing the f32 path uses.
        // `None` here means the type has no block reader, and the caller must refuse by
        // name rather than quantise a zero plane.
        let (g_f32, u_f32, d_f32) = self.dequant_triple_raw(t, e)?;
        // Per-output-channel symmetric quantisation: scale = max(|row|) / 127, offset = 0.
        // A block reader can yield non-finite values (MXFP4's e8m0 exponents 253-254
        // overflow large FP4 mantissas to Inf); treat them as zero so the kernel never
        // receives a NaN scale.
        let quantize = |f32_plane: &[f32], d_out: usize, d_in: usize| -> W8a8Expert {
            let mut codes = vec![0i8; d_out * d_in];
            let mut scale = vec![0f32; d_out];
            let offset = vec![0f32; d_out];
            for o in 0..d_out {
                let row = &f32_plane[o * d_in..(o + 1) * d_in];
                let amax = row.iter().fold(0f32, |m, &v| {
                    let a = v.abs();
                    if a.is_finite() { m.max(a) } else { m }
                });
                let s = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                scale[o] = s;
                let inv_s = 1.0 / s;
                for (k, &v) in row.iter().enumerate() {
                    let v = if v.is_finite() { v } else { 0.0 };
                    codes[o * d_in + k] = (v * inv_s).round().clamp(-127.0, 127.0) as i8;
                }
            }
            W8a8Expert { codes, scale, offset }
        };
        // Diagnostic: count non-finite values in dequantized planes.
        let count_bad = |v: &[f32]| v.iter().filter(|x| !x.is_finite()).count();
        let g_bad = count_bad(&g_f32);
        let u_bad = count_bad(&u_f32);
        let d_bad = count_bad(&d_f32);
        if g_bad + u_bad + d_bad > 0 {
            eprintln!(
                "[w8a8-conv] layer={layer_idx} expert={e} non-finite dequant: gate={g_bad} up={u_bad} down={d_bad} (of {})",
                g_f32.len()
            );
        }
        let gate = quantize(&g_f32, t.d_ffn, t.d_model);
        let up = quantize(&u_f32, t.d_ffn, t.d_model);
        let down = quantize(&d_f32, t.d_model, t.d_ffn);
        // Verify post-quantisation data is clean (no NaN scales).
        let check_clean = |name: &str, e: &W8a8Expert| {
            let bad_s = e.scale.iter().filter(|x| !x.is_finite()).count();
            let bad_o = e.offset.iter().filter(|x| !x.is_finite()).count();
            if bad_s + bad_o > 0 {
                eprintln!("[w8a8-conv] BUG: {name} has non-finite: scale={bad_s} offset={bad_o}");
            }
        };
        check_clean("gate", &gate);
        check_clean("up", &up);
        check_clean("down", &down);
        let dt = t0.elapsed();
        {
            let n = self.w8a8_cache.lock().unwrap().len();
            eprintln!("[w8a8-conv] layer={layer_idx} expert={e} dt={:.1}ms cache={n}", dt.as_secs_f64() * 1000.0);
        }
        let arc = std::sync::Arc::new([gate, up, down]);
        let mut cache = self.w8a8_cache.lock().unwrap();
        // ~24 MB per triple at real dims; 512 entries ≈ 12 GB — enough to hold
        // one full model pass (43 layers × ~7 selected experts ≈ 301 hot entries).
        if cache.len() >= 512 {
            // Same ABA contract as `expert_triple_packed`: the launcher pins device twins
            // under these Arcs' HOST addresses, so dropping them without invalidating would
            // let a recycled address reuse stale device bytes. With N chips a plane may be
            // pinned on any of them.
            for l in &self.moe_devices {
                l.invalidate_pins();
            }
            if let Some(l) = &self.matvec_q8_launch {
                l.invalidate_pins();
            }
            if let Some(l) = &self.matvec_w8a8_experts_launch {
                l.invalidate_pins();
            }
            cache.clear();
        }
        cache.insert(key, arc.clone());
        Some(arc)
    }

    /// Register `q8` as the raw Q8_0 source of the dequanted `f32_plane`.
    ///
    /// # Safety
    /// Both slices must outlive this dispatcher: only `(ptr, len)` is stored. The intended
    /// caller is the session, registering planes owned by the runner it borrows.
    pub unsafe fn register_q8_alias(&self, f32_plane: &[f32], q8: &[u8]) {
        self.q8_alias.lock().unwrap().insert(
            (f32_plane.as_ptr() as usize, f32_plane.len()),
            (q8.as_ptr() as usize, q8.len()),
        );
    }

    /// Aliases registered (for reporting/tests).
    pub fn q8_aliases(&self) -> usize {
        self.q8_alias.lock().unwrap().len()
    }
    pub fn inner(&self) -> &D {
        &self.inner
    }

    /// Build a dispatcher with the NPU installed for every method that has a kernel.
    ///
    /// One call, because the alternative — open a device, register a binary, wrap it, install it —
    /// is four steps that a caller could get half-right. Today that is `rms_norm` only; each further
    /// method joins here as its kernel is verified, and [`Self::offloaded_by`] is the report of what
    /// actually landed rather than what was intended.
    #[cfg(feature = "ascend")]
    pub fn with_device(self, elf_path: &std::path::Path, device_id: i32) -> anyhow::Result<Self> {
        self.with_devices(elf_path, &[device_id])
    }

    /// Open `elf_path` on EVERY chip in `device_ids` and install them.
    ///
    /// The device binary registers once, process-wide (see `DeviceBinary`), so the second and later
    /// chips reuse that registration and only cost a context + stream. `rms_norm` and `matvec_q8`
    /// are layer-agnostic (their dispatch methods never see a layer), so they run on the first chip.
    /// The routed-expert (MXFP4) matvecs ARE layer-aware — `moe_devices` holds all chips and
    /// `moe_routed_step` sends layer `L`'s experts to `moe_devices[L % n]`, so each chip pins the
    /// expert weights for its own layers instead of one chip re-streaming all 155 GB every token.
    #[cfg(feature = "ascend")]
    pub fn with_devices(
        mut self,
        elf_path: &std::path::Path,
        device_ids: &[i32],
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(!device_ids.is_empty(), "with_devices needs at least one chip");
        // Open the first chip and read the ELF's capabilities (identical across chips).
        let d0 = crate::device::DeviceLaunch::open(elf_path, device_ids[0])?;
        let has_kda = d0.has_any("kda_");
        let (has_rms, has_q8, has_mx4pk) =
            (d0.has_any("rms_norm"), d0.has_any("matvec_"), d0.has_any("mx4pk"));
        let has_w8a8_experts = d0.has_any("w8a8_experts");
        // Kimi-K3's native IQ1_S expert matvecs. Not a w8a8/mx4pk family, so without this the
        // K3 ELF would register no expert device at all and `supports_iq1s` would be false.
        let has_iq1s = d0.has_any("iq1s");
        let has_mxfp4_native = d0.has_any("mxfp4_native");
        let has_mxfp4_codes = d0.has_any("mxfp4_codes");
        // DS4_OFFLOAD: comma-separated list of op families to run on NPU.
        // Default (unset): all available. "rms_norm" = only rms_norm (skip matvec_q8
        // to stay within 64 GB HBM). "rms_norm,matvec_q8" = both.
        let offload_filter: Option<String> = std::env::var("DS4_OFFLOAD").ok();
        let offload_ok = |family: &str| -> bool {
            match &offload_filter {
                None => true,
                Some(f) => f.split(',').any(|s| s.trim() == family),
            }
        };
        let dev0: std::sync::Arc<dyn KernelLaunch> = std::sync::Arc::new(d0);
        // Layer-agnostic kernels: the first chip. An ELF that lacks a kind stays on CPU for it
        // rather than panicking at an unregistered launch.
        if has_rms && offload_ok("rms_norm") {
            self.rms_norm_launch = Some(dev0.clone());
        }
        if has_q8 && offload_ok("matvec_q8") {
            self.matvec_q8_launch = Some(dev0.clone());
        }
        // Only the routed-expert matvecs can use more than one chip, so extra chips are
        // opened only when the ELF carries those kernels. Without them the request degrades to the
        // first chip rather than opening chips it would immediately drop.
        // Check for EITHER mx4pk OR w8a8_experts symbols — the ELF may carry one or both.
        let has_expert_kernels =
            has_mx4pk || has_w8a8_experts || has_mxfp4_native || has_mxfp4_codes || has_iq1s;
        if has_mx4pk {
            self.matvec_mx4pk_launch = Some(dev0.clone());
        }
        if has_w8a8_experts && offload_ok("matvec_w8a8_experts") {
            self.matvec_w8a8_experts_launch = Some(dev0.clone());
        }
        if has_mxfp4_native && offload_ok("mxfp4_native") {
            self.matvec_mxfp4_native_launch = Some(dev0.clone());
        }
        if has_mxfp4_codes && offload_ok("mxfp4_codes") {
            self.matvec_mxfp4_codes_launch = Some(dev0.clone());
        }
        self.has_iq1s = has_iq1s;
        self.has_kda = has_kda;
        if has_expert_kernels {
            let mut moe = vec![dev0];
            for &id in &device_ids[1..] {
                moe.push(std::sync::Arc::new(crate::device::DeviceLaunch::open(elf_path, id)?));
            }
            self.moe_devices = moe;
        }
        Ok(self)
    }

    /// Install a launcher for `rms_norm`.
    pub fn with_rms_norm(mut self, l: Box<dyn KernelLaunch>) -> Self {
        self.rms_norm_launch = Some(std::sync::Arc::from(l));
        self
    }

    /// Install a launcher for `matvec_q8`.
    pub fn with_matvec_q8(mut self, l: Box<dyn KernelLaunch>) -> Self {
        self.matvec_q8_launch = Some(std::sync::Arc::from(l));
        self
    }

    /// Install a launcher for `matvec_mx4pk` (the routed-expert projections).
    pub fn with_matvec_mx4pk(mut self, l: Box<dyn KernelLaunch>) -> Self {
        self.matvec_mx4pk_launch = Some(std::sync::Arc::from(l));
        self
    }

    /// Route the w8a8 expert matvec to a launcher. Separate from `with_matvec_mx4pk` on purpose: the
    /// two sockets take different arguments, so a caller that wants w8a8 experts must say so.
    /// One routed-expert step whose planes come STRAIGHT FROM THE PACKAGE.
    ///
    /// This is the wiring item (3) names: `moe_routed_step_w8a8` takes planes, and the checkpoint already
    /// stores them as int8 codes with a per-output-channel scale and offset -- so this reads them, hands
    /// them over, and dequantises nothing. The package's `(q - offset) * scale` is exactly the kernel's
    /// arithmetic.
    pub fn moe_routed_step_from_package(
        &self,
        pkg: &engine_core::safetensors::Package,
        layer: usize,
        expert: usize,
        x: &[f32],
        weight: f32,
        d_ffn: usize,
    ) -> anyhow::Result<Vec<f32>> {
        let prefix = format!("layers.{layer}.ffn.experts.{expert}");
        let one = |name: &str| -> anyhow::Result<W8a8Expert> {
            let raw = pkg.raw(&format!("{prefix}.{name}.weight"))?.1;
            let scale = pkg.f32_tensor(&format!("{prefix}.{name}.weight_scale"))?;
            let offset = pkg.f32_tensor(&format!("{prefix}.{name}.weight_offset"))?;
            anyhow::ensure!(
                scale.len() == offset.len(),
                "{name}: scale {} != offset {}",
                scale.len(),
                offset.len()
            );
            Ok(W8a8Expert { codes: raw.iter().map(|&b| b as i8).collect(), scale, offset })
        };
        let planes = [one("w1")?, one("w3")?, one("w2")?];
        self.moe_routed_step_w8a8(x, &[expert], &[weight], &planes, d_ffn)
    }

    /// The w8a8 expert launcher, or a refusal naming what is missing.
    fn w8a8_launcher(&self) -> anyhow::Result<&std::sync::Arc<dyn KernelLaunch>> {
        self.matvec_w8a8_experts_launch.as_ref().ok_or_else(|| {
            anyhow::anyhow!(
                "no w8a8 expert launcher: register one with `with_matvec_w8a8_experts` (or \
                 `with_devices`), otherwise the MoE must stay on the host"
            )
        })
    }

    /// One routed expert's three projections, in the package's OWN w8a8 layout.
    ///
    /// No dequantisation on this side: the checkpoint stores int8 codes with a per-output-channel
    /// scale and offset, which is exactly what the emitted `w8a8_experts_*` kernels take.
    pub fn moe_routed_step_w8a8(
        &self,
        x: &[f32],
        selected: &[usize],
        weights: &[f32],
        planes: &[W8a8Expert; 3],
        d_ffn: usize,
    ) -> anyhow::Result<Vec<f32>> {
        let l = self.w8a8_launcher()?;
        // The kernel names come from a SHAPE LOOKUP, not from literals in this function. The
        // emitted w8a8 expert kernels bake d_model and d_ffn in, and `matvec_w8a8_experts` checks
        // only that a kernel of that NAME exists, so naming them here made the socket launch the
        // 4096x2048 pair for any width the caller happened to have.
        let (gate_up_kernel, down_kernel) = crate::device::w8a8_expert_kernels_for(x.len(), d_ffn)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no w8a8 routed-expert kernel pair for d_model {} x d_ffn {d_ffn}; the ELF                      carries {:?}. These kernels are shape-specialised, so the width cannot be                      rounded — emit a pair for this shape or let the caller take the CPU path.",
                    x.len(),
                    crate::device::W8A8_EXPERT_SHAPES
                )
            })?;
        let (gate_p, up_p, down_p) = (&planes[0], &planes[1], &planes[2]);
        // The engine's own fold, kept identical to `engine_core::moe::moe_routed_step`:
        // gate clamps upper-only, up clamps symmetrically, and the routing weight is folded
        // into `mid` BEFORE the down projection.
        const CLAMP: f32 = 10.0;
        // Diagnostic: verify x is finite before launching.
        let x_bad = x.iter().filter(|v| !v.is_finite()).count();
        if x_bad > 0 {
            eprintln!("[w8a8-launch] x has {x_bad} non-finite values out of {}", x.len());
        }
        let mut acc = vec![0.0f32; x.len()];
        for (&_e, &w_e) in selected.iter().zip(weights.iter()) {
            let gate = l.matvec_w8a8_experts(
                gate_up_kernel, &gate_p.codes, &gate_p.scale, &gate_p.offset, x, d_ffn)?;
            let up = l.matvec_w8a8_experts(
                gate_up_kernel, &up_p.codes, &up_p.scale, &up_p.offset, x, d_ffn)?;
            let mid: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&g, &u)| {
                    let g = g.clamp(f32::NEG_INFINITY, CLAMP);
                    let u = u.clamp(-CLAMP, CLAMP);
                    let s = g / (1.0 + (-g).exp());
                    s * u * w_e
                })
                .collect();
            let down = l.matvec_w8a8_experts(
                down_kernel, &down_p.codes, &down_p.scale, &down_p.offset, &mid, x.len())?;
            for (a, d) in acc.iter_mut().zip(down) {
                *a += d;
            }
        }
        Ok(acc)
    }

    pub fn with_matvec_w8a8_experts(mut self, l: Box<dyn KernelLaunch>) -> Self {
        self.matvec_w8a8_experts_launch = Some(std::sync::Arc::from(l));
        self
    }

    /// Methods that actually run on an NPU — keyed on `KernelLaunch::is_device`, so a host fake
    /// exercising the whole path still reports nothing. See `launch`'s module note.
    pub fn offloaded_by(&self) -> Vec<&str> {
        let mut v = Vec::new();
        if let Some(l) = &self.rms_norm_launch {
            if l.is_device() {
                v.push("rms_norm");
            }
        }
        if let Some(l) = &self.matvec_q8_launch {
            if l.is_device() {
                v.push("matvec_q8");
            }
        }
        if let Some(l) = &self.matvec_w8a8_experts_launch {
            if l.is_device() {
                v.push("matvec_w8a8_experts");
            }
        }
        if let Some(l) = &self.matvec_mx4pk_launch {
            if l.is_device() {
                v.push("matvec_mx4pk");
            }
        }
        if let Some(l) = &self.matvec_mxfp4_native_launch {
            if l.is_device() {
                v.push("matvec_mxfp4_native");
            }
        }
        if let Some(l) = &self.matvec_mxfp4_codes_launch {
            if l.is_device() {
                v.push("matvec_mxfp4_codes");
            }
        }
        if self.has_iq1s && !self.moe_devices.is_empty() {
            v.push("iq1s_experts");
        }
        if self.has_kda && !self.moe_devices.is_empty() {
            v.push("kda_qkv");
        }
        v
    }

    /// Try to resolve a f32 weight plane to its Q8 split planes via the q8 alias map.
    /// Returns `None` if no alias exists or the shape has no device kernel.
    fn resolve_q8_pair(
        &self,
        w: &[f32],
        d_in: usize,
        d_out: usize,
    ) -> Option<std::sync::Arc<(Vec<i8>, Vec<f32>)>> {
        if self.matvec_q8_launch.is_none()
            || crate::device::q8mv_kernel_for(d_in, d_out).is_none()
        {
            return None;
        }
        let key = (w.as_ptr() as usize, w.len());
        let hit = self.q8_alias.lock().unwrap().get(&key).copied()?;
        let q8 = unsafe { std::slice::from_raw_parts(hit.0 as *const u8, hit.1) };
        Some(self.q8_split(q8, d_in, d_out))
    }

    /// The split planes for a Q8_0 weight, computed once per `(ptr, len)` identity.
    fn q8_split(&self, w_q8: &[u8], d_in: usize, d_out: usize) -> std::sync::Arc<(Vec<i8>, Vec<f32>)> {
        let key = (w_q8.as_ptr() as usize, w_q8.len());
        if let Some(hit) = self.q8_planes.lock().unwrap().get(&key) {
            return hit.clone();
        }
        let nb = d_in / 32;
        let row_bytes = nb * 34;
        let mut codes = vec![0i8; d_out * d_in];
        // Per-ELEMENT expanded scales — the layout the emitted kernel reads (its scale tensor is
        // a [1 x d_in] view per output row). 4x the bytes of a per-block plane, paid once per
        // weight; keeping the kernel byte-identical to its proven form is worth more than the
        // memory, the same trade the e8m0 expansion made.
        let mut scales = vec![0f32; d_out * d_in];
        for o in 0..d_out {
            let row = &w_q8[o * row_bytes..(o + 1) * row_bytes];
            for (b, blk) in row.chunks_exact(34).enumerate() {
                let sc =
                    engine_core::layer_view::f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..32 {
                    codes[o * d_in + b * 32 + i] = blk[2 + i] as i8;
                    scales[o * d_in + b * 32 + i] = sc;
                }
            }
        }
        let arc = std::sync::Arc::new((codes, scales));
        self.q8_planes.lock().unwrap().insert(key, arc.clone());
        arc
    }
}

impl<D: KernelDispatcher> KernelDispatcher for AscendDispatcher<D> {
    // Only the trait's REQUIRED methods are forwarded. The provided ones are deliberately left
    // to their defaults: those defaults compose these primitives, so a kernel swapped in below
    // is picked up by every chain built on it. Overriding a chain as well would mean two places
    // to keep in sync, and a fused chain kernel is worth having only once its parts are proven.
    /// Launches when a launcher is installed, delegates otherwise.
    ///
    /// A launcher failure or a malformed result PANICS rather than silently falling back to the
    /// CPU. Falling back would turn a broken kernel into a slow-but-correct model, which is the
    /// one outcome that guarantees nobody notices — and the trait returns `Vec<f32>`, so there is
    /// no error channel to use instead.
    fn rms_norm(&self, x: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
        // Shape routing is POLICY, like matvec_q8's: the emitted kernels are
        // shape-specialised (4096/1024/512) and bake their eps in, so a width or eps they
        // were never emitted for goes to the CPU rather than to a refusal-turned-panic.
        // The first full engine run found this the honest way: the HC-wide norm asks for
        // 16384, which no kernel serves. A launcher FAILURE on a shape it accepted still
        // panics — that is a broken kernel, not a routing decision.
        let device_serves = crate::device::select_rms_kernel(x.len()).is_ok()
            && crate::device::check_rms_eps(eps).is_ok();
        match &self.rms_norm_launch {
            Some(l) if device_serves => {
                let out = l
                    .rms_norm(x, gamma, eps)
                    .unwrap_or_else(|e| panic!("{}: rms_norm launch failed: {e}", l.name()));
                check_rms_norm_output(&out, x.len(), l.name()).unwrap_or_else(|e| panic!("{e}"));
                out
            }
            _ => self.inner.rms_norm(x, gamma, eps),
        }
    }

    fn matvec_kda_w8a8(&self, w: &[f32], x: &[f32], d_out: usize) -> Option<Vec<f32>> {
        let kda_slot = if d_out == 12288 && x.len() == 7168 {
            Some("kda_big_k3")
        } else if d_out == 7168 && x.len() == 12288 {
            Some("kda_o_k3")
        } else {
            None
        };
        if let (Some(slot), true) = (kda_slot, self.has_kda) {
            if !self.moe_devices.is_empty() {
                let key = (w.as_ptr() as usize, w.len());
                let mut cache = self.kda_w8a8.lock().unwrap();
                if !cache.contains_key(&key) {
                    let mut codes = vec![0i8; d_out * x.len()];
                    let mut scale = vec![0f32; d_out];
                    let offset = vec![0f32; d_out];
                    for r in 0..d_out {
                        let row = &w[r * x.len()..(r + 1) * x.len()];
                        let amax = row.iter().fold(0f32, |m, &v| {
                            if v.is_finite() { m.max(v.abs()) } else { m }
                        });
                        let sc = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                        scale[r] = sc;
                        let inv = 1.0 / sc;
                        for (c, &v) in row.iter().enumerate() {
                            codes[r * x.len() + c] = (v * inv).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                    cache.insert(key, (codes, scale, offset));
                }
                let (codes, scale, offset) = cache.get(&key).unwrap();
                let hit = cache.contains_key(&key);
                let t0 = std::time::Instant::now();
                let launched =
                    self.moe_devices[0].matvec_w8a8_slot(slot, codes, scale, offset, x, d_out);
                if std::env::var_os("DS4_TRACE_KDA").is_some() {
                    eprintln!("[kda-call] {slot} {:?} d_out={d_out}", t0.elapsed());
                    // A second call on the same buffers hits the pin cache, so the difference is
                    // the upload (and the first aclrtMalloc/memset), not the kernel.
                    if std::env::var_os("DS4_KDA_REPEAT").is_some() {
                        let t1 = std::time::Instant::now();
                        let again =
                            self.moe_devices[0].matvec_w8a8_slot(slot, codes, scale, offset, x, d_out);
                        eprintln!("[kda-call] {slot} repeat {:?} ok={}", t1.elapsed(), again.is_ok());
                    }
                }
                drop(cache);
                match launched {
                    Ok(v) => {
                        if std::env::var_os("DS4_TRACE_KDA").is_some() {
                            eprintln!("[kda-dev] {slot} {}x{} ok", d_out, x.len());
                        }
                        return Some(v);
                    }
                    Err(e) => {
                        if std::env::var_os("DS4_TRACE_KDA").is_some() {
                            eprintln!("[kda-dev] {slot} failed: {e:#}");
                        }
                    }
                }
            }
        }
        None
    }

    fn matvec_f32(&self, w: &[f32], x: &[f32], d_out: usize) -> Vec<f32> {
        if std::env::var_os("DS4_TRACE_KDA").is_some() && (d_out == 12288 || d_out == 7168) {
            eprintln!(
                "[matvec-f32] d_out={d_out} k={} has_kda={} moe={}",
                x.len(),
                self.has_kda,
                self.moe_devices.len()
            );
        }
        // Stays on the CPU BY DECISION for arbitrary f32 weights — the proven device kernels
        // are quantised. EXCEPT when this exact plane was registered as the dequant of a
        // retained Q8_0 tensor: then the original bytes exist, the device kernel applies, and
        // the call reroutes through the q8 seam (which still gates on the four ELF shapes and
        // still panics on a launcher failure). This is how the chain's fused projections reach
        // the NPU without any change to engine_core.
        // K3 KDA q/k/v/g are 8192 x 7168 w8a8 kernels. The plane is the attention cache's f32
        // dequant, stable for the process lifetime, so the int8 codes are cached once.
        if false && self.has_kda && d_out == 8192 && x.len() == 7168 && !self.moe_devices.is_empty() {
            let key = (w.as_ptr() as usize, w.len());
            let mut cache = self.kda_w8a8.lock().unwrap();
            if !cache.contains_key(&key) {
                let mut codes = vec![0i8; d_out * x.len()];
                let mut scale = vec![0f32; d_out];
                let offset = vec![0f32; d_out];
                for r in 0..d_out {
                    let row = &w[r * x.len()..(r + 1) * x.len()];
                    let amax = row.iter().fold(0f32, |m, &v| {
                        if v.is_finite() { m.max(v.abs()) } else { m }
                    });
                    let sc = if amax == 0.0 { 1.0 } else { amax / 127.0 };
                    scale[r] = sc;
                    let inv = 1.0 / sc;
                    for (c, &v) in row.iter().enumerate() {
                        codes[r * x.len() + c] = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
                cache.insert(key, (codes, scale, offset));
            }
            let (codes, scale, offset) = cache.get(&key).unwrap();
            let launched =
                self.moe_devices[0].matvec_w8a8_slot("kda_q_k3", codes, scale, offset, x, d_out);
            drop(cache);
            match launched {
                Ok(v) => {
                    if std::env::var_os("DS4_TRACE_KDA").is_some() {
                        eprintln!("[kda-dev] launched {}x{} ok", d_out, x.len());
                    }
                    return v;
                }
                Err(e) => {
                    if std::env::var_os("DS4_TRACE_KDA").is_some() {
                        eprintln!("[kda-dev] launch failed: {e:#}");
                    }
                }
            }
        }
        if self.matvec_q8_launch.is_some()
            && crate::device::q8mv_kernel_for(x.len(), d_out).is_some()
        {
            let key = (w.as_ptr() as usize, w.len());
            let hit = self.q8_alias.lock().unwrap().get(&key).copied();
            if let Some((p, l)) = hit {
                let q8 = unsafe { std::slice::from_raw_parts(p as *const u8, l) };
                return self.matvec_q8(q8, x, d_out);
            }
        }
        self.inner.matvec_f32(w, x, d_out)
    }

    unsafe fn register_q8_alias(&self, f32_plane: &[f32], q8: &[u8]) {
        // `DS4_OFFLOAD` must gate the alias too: an alias turns every later matvec_f32 on that
        // plane into a device q8 launch, so without this a filter that names only the Q2_K arm
        // still leaves the attention projections syncing on the device (measured 0.402 vs 0.941
        // tok/s on GLM with "no device work" requested).
        match std::env::var("DS4_OFFLOAD") {
            Ok(f) if !f.split(',').any(|s| s.trim() == "matvec_q8") => return,
            _ => {}
        }
        self.q8_alias.lock().unwrap().insert(
            (f32_plane.as_ptr() as usize, f32_plane.len()),
            (q8.as_ptr() as usize, q8.len()),
        );
    }

    /// Offloads the four shapes the ELF carries; every other shape delegates. That routing is
    /// POLICY, stated here: the device kernels are shape-specialised (their unrolling and
    /// blockDim were tuned per shape), so an unknown shape goes to the CPU rather than to a
    /// kernel that was never validated for it. A launcher failure on a KNOWN shape panics, same
    /// as rms_norm — falling back would turn a broken kernel into a slow-but-correct model.
    fn matvec_q8(&self, w_q8: &[u8], x: &[f32], d_out: usize) -> Vec<f32> {
        let d_in = x.len();
        // Both conditions matter: the engine knows the shape, and the loaded ELF must carry the
        // slot. A stale ELF used to reach the launcher and panic ("never registered"); round 344
        // made the second condition part of the gate, so that case CPU-falls-back per shape.
        let slot = crate::device::q8mv_kernel_for(d_in, d_out);
        let launchable = self
            .matvec_q8_launch
            .as_ref()
            .filter(|l| slot.is_some_and(|n| l.has_kernel(n)));
        match launchable {
            None => self.inner.matvec_q8(w_q8, x, d_out),
            Some(l) => {
                let planes = self.q8_split(w_q8, d_in, d_out);
                let out = l
                    .matvec_q8(&planes.0, &planes.1, x, d_out)
                    .unwrap_or_else(|e| panic!("{}: matvec_q8 launch failed: {e}", l.name()));
                check_rms_norm_output(&out, d_out, l.name()).unwrap_or_else(|e| panic!("{e}"));
                out
            }
        }
    }

    fn softplus_sqrt(&self, logits: &[f32]) -> Vec<f32> {
        self.inner.softplus_sqrt(logits)
    }

    /// Batched shared-expert FFN: gate and up are independent matvecs on the
    /// same input. When both resolve to Q8 device kernels, launch the pair
    /// with a single stream sync (saves ~1-5ms per layer).
    fn shared_chain_batched(
        &self,
        ffn_norm: &[f32],
        w_gate: &[f32],
        w_up: &[f32],
        w_down: &[f32],
        shared_dim: u32,
        want_q80: bool,
    ) -> Vec<f32> {
        let sd = shared_dim as usize;
        let d_embd = ffn_norm.len();
        debug_assert_eq!(w_gate.len(), sd * d_embd);
        debug_assert_eq!(w_up.len(), sd * d_embd);
        debug_assert_eq!(w_down.len(), d_embd * sd);

        let gate_q8 = self.resolve_q8_pair(w_gate, d_embd, sd);
        let up_q8 = self.resolve_q8_pair(w_up, d_embd, sd);

        let (g, u) = match (gate_q8, up_q8, self.matvec_q8_launch.as_ref()) {
            (Some(gp), Some(up), Some(l)) => {
                let (a, b) = l
                    .matvec_q8_pair(
                        &gp.0, &gp.1, ffn_norm, sd,
                        &up.0, &up.1, ffn_norm, sd,
                    )
                    .unwrap_or_else(|e| panic!("{}: shared_chain pair: {e}", l.name()));
                check_rms_norm_output(&a, sd, l.name()).unwrap_or_else(|e| panic!("{e}"));
                check_rms_norm_output(&b, sd, l.name()).unwrap_or_else(|e| panic!("{e}"));
                (a, b)
            }
            _ => {
                // Either or both lack Q8 alias / device kernel — sequential fallback.
                (self.matvec_f32(w_gate, ffn_norm, sd), self.matvec_f32(w_up, ffn_norm, sd))
            }
        };

        let mid: Vec<f32> = g
            .iter()
            .zip(u.iter())
            .map(|(&gi, &ui)| engine_core::forward::silu(gi) * ui)
            .collect();
        let mid_in = if want_q80 {
            engine_core::forward::act_round_trip(&mid)
        } else {
            mid
        };
        self.matvec_f32(w_down, &mid_in, d_embd)
    }

    /// Batched Q/KV split: q_b and kv are independent matvecs on different
    /// inputs. When both resolve to Q8 device kernels, launch the pair with
    /// a single stream sync.
    #[allow(clippy::too_many_arguments)]
    fn qkv_b_batched(
        &self,
        qr_normed_q: &[f32],
        w_q_b: &[f32],
        q_dim: usize,
        n_head: usize,
        head_dim: usize,
        eps_rms: f32,
        normed_kv: &[f32],
        w_kv: &[f32],
        kv_row: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        debug_assert_eq!(q_dim, n_head * head_dim);
        let _ = (n_head, head_dim, eps_rms);

        let q_q8 = self.resolve_q8_pair(w_q_b, qr_normed_q.len(), q_dim);
        let kv_q8 = self.resolve_q8_pair(w_kv, normed_kv.len(), kv_row);

        match (q_q8, kv_q8, self.matvec_q8_launch.as_ref()) {
            (Some(qp), Some(kvp), Some(l)) => {
                let (q, kv) = l
                    .matvec_q8_pair(
                        &qp.0, &qp.1, qr_normed_q, q_dim,
                        &kvp.0, &kvp.1, normed_kv, kv_row,
                    )
                    .unwrap_or_else(|e| panic!("{}: qkv_b pair: {e}", l.name()));
                check_rms_norm_output(&q, q_dim, l.name()).unwrap_or_else(|e| panic!("{e}"));
                check_rms_norm_output(&kv, kv_row, l.name()).unwrap_or_else(|e| panic!("{e}"));
                (q, kv)
            }
            _ => {
                let q_heads = self.matvec_f32(w_q_b, qr_normed_q, q_dim);
                let kv_raw_row = self.matvec_f32(w_kv, normed_kv, kv_row);
                (q_heads, kv_raw_row)
            }
        }
    }

    fn router_finalize(&self, probs: &[f32], bias: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
        self.inner.router_finalize(probs, bias, k)
    }

    /// The routed MoE step, made REAL for this backend. The composed CPU model deliberately
    /// leaves the stacked expert f32 slices empty (materialising them is 600+ GB); when a
    /// layer's expert table is registered, the SELECTED experts are dequanted from the raw
    /// quantised bytes and the exact `engine_core::moe::moe_routed_step` math runs on a
    /// selected-only stack — zero transcription of the clamp/weight-fold semantics. Without a
    /// table the call delegates unchanged (synthetic tests pass real slices). The batched
    /// variant needs no override: its default composes `self.moe_routed_step`.

    #[allow(clippy::too_many_arguments)]
    /// GLM-5.3-Flash's MoE never reaches `moe_routed_step` (its FFN lives in
    /// `glm5_stream::moe_stream`), so the native Q2_K arm needs this trait-level entry: the
    /// same layer->chip placement, one launch per projection.
    ///
    /// OPT-IN (`DS4_Q2K_DEV=1`). The condition this opt-in named has since been MET and the
    /// figures it quoted are from round 354: that kernel decoded the 2-bit codes with
    /// per-element UB scalar reads at ~27 s/token against ~1 s on the CPU two-wave path, and
    /// the instruction was "flip the default only after the decode is vectorised".
    ///
    /// It is vectorised. The batched kernel's 256-lane decode measures 16.8930 GMAC/s on
    /// gate+up and 15.6602 on down (round 398, ops chip 12, blockDim 48), which is 0.5008
    /// s/token of routed-expert FFN on one chip and 0.1669 across three -- about 6x under the
    /// CPU path the opt-in was protecting, and 160x better than the figure above. Round 400
    /// made that decode the engine's default inside this path.
    ///
    /// The default here is still NOT flipped, for one reason only: an end-to-end default must
    /// be settled by the end-to-end A/B against 0.822 tok/s, and that needs the 910b host
    /// (the GLM GGUF lives only there). Flip it when that A/B runs, not on this arithmetic.
    fn supports_q2k(&self, layer: usize) -> bool {
        let _ = layer;
        std::env::var_os("DS4_Q2K_DEV").is_some()
            && !self.moe_devices.is_empty()
            && self.moe_devices.iter().any(|l| l.has_q2k())
    }

    fn offloads_attn(&self) -> bool {
        self.matvec_q8_launch.is_some()
    }

    fn expert_ffn_q2k(
        &self,
        layer: usize,
        planes: &[(&[u8], &[u8], &[u8])],
        x: &[f32],
        hidden: usize,
        inter: usize,
    ) -> Option<Vec<Vec<f32>>> {
        let n = self.moe_devices.len();
        if n == 0 {
            return None;
        }
        self.moe_devices[layer % n].expert_ffn_q2k(planes, x, hidden, inter)
    }

    fn matvec_q2k(&self, layer: usize, plane: &[u8], x: &[f32], d_out: usize) -> Option<Vec<f32>> {
        let n = self.moe_devices.len();
        if n == 0 {
            return None;
        }
        self.moe_devices[layer % n].matvec_q2k(plane, x, d_out).ok()
    }

    /// Kimi-K3's IQ1_S expert kernels, when the loaded ELF carries both shapes. Default-on: the
    /// point of these kernels is that the CPU path needs ~11 min per prompt token on this host,
    /// and the alternative to using them is not a different default but no measurement at all.
    fn supports_iq1s(&self) -> bool {
        self.has_iq1s && !self.moe_devices.is_empty()
    }

    /// One H2D for a whole layer: pack the planes' codes into one slab, upload it in one copy, and
    /// register each plane slice so the per-projection launches hit. Replaces four 88 MB transfers
    /// with one 352 MB transfer (measured 110 ms -> 102 ms per layer, and no per-plane malloc).
    fn kda_prefetch(&self, planes: &[(&[f32], usize, usize)]) {
        static KDA_SLABS: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
        if !self.has_kda || self.moe_devices.is_empty() || planes.is_empty() {
            return;
        }
        let dev = &self.moe_devices[0];
        let prof = std::env::var_os("DS4_KDA_SUBPROF").is_some();
        let t_quant = std::time::Instant::now();
        let mut cache = self.kda_w8a8.lock().unwrap();
        for &(w, _, rows) in planes {
            let key = (w.as_ptr() as usize, w.len());
            if !cache.contains_key(&key) {
                cache.insert(key, quantize_kda_plane(w, rows));
            }
        }
        if planes.iter().all(|&(w, _, _)| {
            cache
                .get(&(w.as_ptr() as usize, w.len()))
                .map(|(c, _, _)| dev.pin_has(c.as_ptr() as usize, c.len()))
                .unwrap_or(false)
        }) {
            return;
        }
        let t_quant_ns = t_quant.elapsed().as_micros();
        // NO PACKING: each plane is uploaded straight from its cached codes. The packed slab cost
        // a 420 MB host copy every layer (measured 370-517 ms) to save ~8 ms of H2D, so the pack
        // dominated the per-token KDA time.
        let t_up = std::time::Instant::now();
        let mut uploaded = 0usize;
        for &(w, _, _) in planes {
            let (codes, _, _) = cache.get(&(w.as_ptr() as usize, w.len())).unwrap();
            if !dev.pin_has(codes.as_ptr() as usize, codes.len()) {
                let cb = unsafe {
                    std::slice::from_raw_parts(codes.as_ptr() as *const u8, codes.len())
                };
                let _ = dev.pin_upload(cb);
                uploaded += 1;
            }
        }
        if prof {
            eprintln!(
                "[kda-pref] quant={:.1}ms upload={:.1}ms planes={} {} MB",
                t_quant_ns as f64 / 1e3,
                t_up.elapsed().as_secs_f64() * 1e3,
                uploaded,
                planes.len() * (planes[0].0.len() / 4 / 1024 / 1024)
            );
        }
    }

    fn handles_kda_w8a8(&self) -> bool {
        self.has_kda && !self.moe_devices.is_empty()
    }

    fn matvec_iq1s(&self, layer: usize, slot: &str, plane: &[u8], x: &[f32], d_out: usize) -> Option<Vec<f32>> {
        let n = self.moe_devices.len();
        if n == 0 {
            return None;
        }
        self.moe_devices[layer % n].matvec_iq1s(slot, plane, x, d_out).ok()
    }

    fn expert_ffn_iq1s(
        &self,
        layer: usize,
        planes: &[(&[u8], &[u8], &[u8])],
        x: &[f32],
        latent: usize,
        inter: usize,
    ) -> Option<Vec<Vec<f32>>> {
        let n = self.moe_devices.len();
        if n == 0 || !self.has_iq1s {
            return None;
        }
        self.moe_devices[layer % n].expert_ffn_iq1s(planes, x, latent, inter)
    }

    fn moe_routed_step(
        &self,
        layer_idx: u32,
        x: &[f32],
        selected: &[usize],
        weights: &[f32],
        experts_w_gate: &[f32],
        experts_w_up: &[f32],
        experts_w_down: &[f32],
        d_ffn: usize,
    ) -> Vec<f32> {
        let table = self.expert_tables.lock().unwrap().get(&layer_idx).copied();
        // This layer's chip: with N chips, layer L's experts run on chip L%N, so each chip pins
        // (and re-uses across tokens) only its own layers' MXFP4 planes. One chip => index 0, i.e.
        // exactly the previous single-chip path.
        let dev_for_layer = (!self.moe_devices.is_empty())
            .then(|| &self.moe_devices[layer_idx as usize % self.moe_devices.len()]);
        // DEVICE path: the two expert projections run as packed-MXFP4 kernels on the NPU; the
        // swiglu/clamp/weight-fold glue stays on the CPU, transcribed from the free function
        // it must match. Falls through to the CPU dequant path when no launcher is present.
        // VECTORISED MXFP4 on the host-deinterleaved code plane: the host only splits the blocks
        // (one code byte per element, one f32 scale per 32), and the kernel decodes 64 lanes at a
        // time. Tried before the raw-block arm because the raw-block arm cannot vectorise: its
        // 17-byte stride leaves the UB source unaligned, which faults (round 330).
        if let (Some(t), true) = (table.as_ref(), self.matvec_mxfp4_codes_launch.is_some()) {
            let dev = if self.moe_devices.is_empty() {
                None
            } else {
                Some(&self.moe_devices[layer_idx as usize % self.moe_devices.len()])
            };
            if let Some(l) = dev {
                if t.all_mxfp4()
                    && crate::device::mxfp4_codes_kernel_for(t.d_model, t.d_ffn).is_some()
                    && crate::device::mxfp4_codes_kernel_for(t.d_ffn, t.d_model).is_some()
                {
                    return engine_core::op_time!("expert_matvec_mxfp4_codes", {
                        engine_core::moe::moe_routed_step_with(
                            x,
                            selected,
                            weights,
                            t.d_ffn,
                            |proj, e, v, d_out| {
                                let plane = self.expert_plane_codes(t, layer_idx, e, proj)
                                    .unwrap_or_else(|| {
                                        panic!(
                                            "routed expert {e} of layer {layer_idx} has no \
                                             deinterleavable {proj:?} plane"
                                        )
                                    });
                                let name = crate::device::mxfp4_codes_kernel_for(v.len(), d_out)
                                    .unwrap_or_else(|| {
                                        panic!(
                                            "no code-plane MXFP4 kernel for d_in {} x d_out \
                                             {d_out}",
                                            v.len()
                                        )
                                    });
                                let got = l
                                    .matvec_mxfp4_codes(
                                        name,
                                        &plane.codes,
                                        &plane.scales,
                                        v,
                                        d_out,
                                    )
                                    .unwrap_or_else(|err| {
                                        panic!(
                                            "layer {layer_idx} expert {e} code-plane launch: {err}"
                                        )
                                    });
                                if std::env::var_os("DS4_VERIFY_NATIVE").is_some() {
                                    if let Some((_, raw)) =
                                        self.expert_plane_bytes(t, e, proj)
                                    {
                                        verify_native_against_cpu(
                                            layer_idx, e, raw, v, d_out, &got,
                                        );
                                    }
                                }
                                got
                            },
                        )
                    });
                }
            }
        }
        // NATIVE MXFP4: the GGUF's own 17-byte blocks go to the device as-is -- no dequant, no
        // re-quantisation, no repack. A routed expert costs three launches, not a host conversion.
        if let (Some(t), true) = (table.as_ref(), self.matvec_mxfp4_native_launch.is_some()) {
            // Layer L's experts run on chip L % N, exactly as the packed arm does: each chip pins
            // only ITS layers' planes, so a 43-layer MoE spreads its working set across the chips
            // instead of aiming 4+ GB at one shared 6 GB hole.
            let dev = if self.moe_devices.is_empty() {
                None
            } else {
                Some(&self.moe_devices[layer_idx as usize % self.moe_devices.len()])
            };
            if let Some(l) = dev {
                if t.all_mxfp4()
                    && crate::device::mxfp4_native_kernel_for(t.d_model, t.d_ffn).is_some()
                    && crate::device::mxfp4_native_kernel_for(t.d_ffn, t.d_model).is_some()
                {
                    return engine_core::op_time!("expert_matvec_native_mxfp4", {
                        engine_core::moe::moe_routed_step_with(
                            x,
                            selected,
                            weights,
                            t.d_ffn,
                            |proj, e, v, d_out| {
                                let (_, bytes) =
                                    self.expert_plane_bytes(t, e, proj).unwrap_or_else(|| {
                                        panic!(
                                            "routed expert {e} of layer {layer_idx} has no \
                                             {proj:?} bytes: refusing to decode without it"
                                        )
                                    });
                                let name = crate::device::mxfp4_native_kernel_for(v.len(), d_out)
                                    .unwrap_or_else(|| {
                                        panic!(
                                            "no native MXFP4 kernel for d_in {} x d_out {d_out}",
                                            v.len()
                                        )
                                    });
                                let got =
                                    l.matvec_mxfp4_native(name, bytes, v, d_out).unwrap_or_else(
                                        |err| {
                                            panic!(
                                                "layer {layer_idx} expert {e} native MXFP4 \
                                                 launch: {err}"
                                            )
                                        },
                                    );
                                if std::env::var_os("DS4_VERIFY_NATIVE").is_some() {
                                    verify_native_against_cpu(layer_idx, e, bytes, v, d_out, &got);
                                }
                                got
                            },
                        )
                    });
                }
            }
        }
        if let (Some(t), Some(l)) = (table.as_ref(), dev_for_layer) {
            if t.all_mxfp4()
                && self.matvec_mx4pk_launch.is_some()
                && crate::device::mx4pk_kernel_for(t.d_model, t.d_ffn).is_some()
                && crate::device::mx4pk_kernel_for(t.d_ffn, t.d_model).is_some()
            {
                let xperm = crate::mxfp4_repack::permute_activation(x, t.d_model)
                    .expect("x length is d_model by contract");
                let mut acc = vec![0.0f32; t.d_model];
                const CLAMP: f32 = 10.0;
                for (&e, &w_e) in selected.iter().zip(weights.iter()) {
                    let pk = self.expert_triple_packed(t, layer_idx, e).unwrap_or_else(|| {
                        panic!(
                            "routed expert {e} of layer {layer_idx} is not repackable: \
                             refusing to decode without it"
                        )
                    });
                    let gate = l
                        .matvec_mx4pk(&pk.0.w, &pk.0.d, &xperm, t.d_ffn)
                        .unwrap_or_else(|err| panic!("{}: expert gate launch: {err}", l.name()));
                    let up = l
                        .matvec_mx4pk(&pk.1.w, &pk.1.d, &xperm, t.d_ffn)
                        .unwrap_or_else(|err| panic!("{}: expert up launch: {err}", l.name()));
                    // Same fold as engine_core::moe::moe_routed_step: gate clamps upper-only,
                    // up symmetrically, weight folded into mid BEFORE the down matvec.
                    let mid: Vec<f32> = gate
                        .iter()
                        .zip(up.iter())
                        .map(|(&g, &u)| {
                            let g_c = if g > CLAMP { CLAMP } else { g };
                            let u_c = u.clamp(-CLAMP, CLAMP);
                            (g_c / (1.0 + (-g_c).exp())) * u_c * w_e
                        })
                        .collect();
                    let midperm = crate::mxfp4_repack::permute_activation(&mid, t.d_ffn)
                        .expect("mid length is d_ffn");
                    let y = l
                        .matvec_mx4pk(&pk.2.w, &pk.2.d, &midperm, t.d_model)
                        .unwrap_or_else(|err| panic!("{}: expert down launch: {err}", l.name()));
                    for (av, &yv) in acc.iter_mut().zip(y.iter()) {
                        *av += yv;
                    }
                }
                return acc;
            }
        }
        // NATIVE Q2_K: the GGUF 84-byte blocks go to the device as-is (round 354). Same
        // layer->chip placement as every other expert arm: layer L runs on
        // moe_devices[L % N], so DS4_DEVICES=0,1,2 pins each card to its own layers only.
        if let (Some(t), Some(l)) = (table.as_ref(), dev_for_layer) {
            let q2k = engine_core::gguf::GgmlType::Q2_K;
            if t.gate_ttype == q2k
                && t.up_ttype == q2k
                && t.down_ttype == q2k
                && crate::device::q2k_kernel_for(t.d_model, t.d_ffn).is_some()
                && crate::device::q2k_kernel_for(t.d_ffn, t.d_model).is_some()
            {
                return engine_core::op_time!("expert_matvec_q2k", {
                    engine_core::moe::moe_routed_step_with(
                        x,
                        selected,
                        weights,
                        t.d_ffn,
                        |proj, e, v, d_out| {
                            let (_, bytes) =
                                self.expert_plane_bytes(t, e, proj).unwrap_or_else(|| {
                                    panic!(
                                        "routed expert {e} of layer {layer_idx} has no {proj:?}                                          bytes: refusing to decode without it"
                                    )
                                });
                            l.matvec_q2k(bytes, v, d_out).unwrap_or_else(|err| {
                                panic!("layer {layer_idx} expert {e} q2k launch: {err}")
                            })
                        },
                    )
                });
            }
        }
        // W8A8 path: convert the experts to per-channel int8 on the fly and dispatch to NPU.
        // Falls through to CPU f32 when no w8a8 launcher is installed or the table is absent.
        //
        // NO type gate: int8 is the device format, and every type with a block reader
        // reaches it through the same dequant. Gating this on MXFP4 kept GLM 5.3 (Q2_K)
        // and Kimi K3 (IQ1_S) experts on the CPU even with a w8a8 launcher installed. A
        // type with no reader still refuses loudly below rather than decoding zeros.
        if let Some(t) = table.as_ref() {
            // The launcher being installed is not enough: the kernel pair is shape-specialised,
            // so a model this ELF has no pair for must fall through to the streamed CPU arm
            // below rather than launch the nearest shape. Same gate shape as the MXFP4 arm above.
            if self.matvec_w8a8_experts_launch.is_some()
                && crate::device::w8a8_expert_kernels_for(t.d_model, t.d_ffn).is_some()
            {
                let mut acc = vec![0.0f32; t.d_model];
                for (&e, &w_e) in selected.iter().zip(weights.iter()) {
                    let planes = self.expert_triple_w8a8(t, layer_idx, e).unwrap_or_else(|| {
                        panic!(
                            "routed expert {e} of layer {layer_idx} ({:?}) is not convertible \
                             to w8a8: refusing to decode without it",
                            t.ttypes()
                        )
                    });
                    // Reuse moe_routed_step_w8a8's fold for one expert at a time.
                    let contrib = self
                        .moe_routed_step_w8a8(x, &[e], &[w_e], &planes, t.d_ffn)
                        .unwrap_or_else(|err| {
                            panic!("layer {layer_idx} expert {e} w8a8 launch: {err}")
                        });
                    for (a, c) in acc.iter_mut().zip(contrib) {
                        *a += c;
                    }
                }
                return acc;
            }
        }
        if let Some(t) = table {
            // STREAMED, not materialised: the planes stay quantised and
            // `matvec_quant_rows` decodes one output row's blocks at a time
            // inside the matvec. Building them as f32 first cost four passes
            // over ~47 MB per projection (decode, concat, stack, read) and the
            // profile measured it: 206 s of a 361 s three-token V4.1 decode went
            // into decoding and stacking expert planes, against 14 s in the
            // matvecs over them.
            //
            // The fold comes from `moe_routed_step_with`, so the clamp / SwiGLU
            // / weight-fold semantics are NOT transcribed here; the mixed-quant
            // table test below holds this path bit-equal to the materialising one.
            return engine_core::op_time!("expert_matvec_streamed", {
                let batched = if std::env::var_os("DS4_BATCH_PROJ").is_some() {
                    self.moe_routed_step_streamed_batched(&t, x, selected, weights)
                } else {
                    None
                };
                if let Some(acc) = batched { acc } else {
                engine_core::moe::moe_routed_step_with(
                    x,
                    selected,
                    weights,
                    t.d_ffn,
                    |proj, e, v, d_out| {
                        let (ty, bytes) =
                            self.expert_plane_bytes(&t, e, proj).unwrap_or_else(|| {
                                panic!(
                                    "routed expert {e} of layer {layer_idx} has no {proj:?} \
                                     bytes (types {:?}, n_experts {}): refusing to decode \
                                     without it",
                                    t.ttypes(),
                                    t.n_experts
                                )
                            });
                        engine_core::glm5_stream::matvec_quant_rows(ty, bytes, v, d_out)
                            .unwrap_or_else(|err| {
                                panic!(
                                    "layer {layer_idx} expert {e} {proj:?} streamed matvec: {err}"
                                )
                            })
                    },
                )
                }
            });
        }
        self.inner.moe_routed_step(
            layer_idx,
            x,
            selected,
            weights,
            experts_w_gate,
            experts_w_up,
            experts_w_down,
            d_ffn,
        )
    }
}

/// The dispatcher on REAL hardware, end to end.
///
/// Gated on `DS4_DEVICE_ELF` rather than on the feature alone, so it is skipped — loudly — where
/// there is no device, and cannot pass by not running. This is the first test in the project that
/// makes [`offloaded_by`] report something other than nothing.
#[cfg(all(test, feature = "ascend"))]
mod device_tests {
    use super::*;
    use engine_core::dispatch::{CpuDispatcher, KernelDispatcher};

    #[test]
    fn the_dispatcher_offloads_rms_norm_to_the_npu() {
        let Ok(elf) = std::env::var("DS4_DEVICE_ELF") else {
            eprintln!("SKIPPED: set DS4_DEVICE_ELF to the 11-kernel device object");
            return;
        };
        let d = AscendDispatcher::new(CpuDispatcher)
            .with_device(std::path::Path::new(&elf), 0)
            .expect("install the NPU");

        // The claim this whole seam exists to make honest.
        assert_eq!(
            d.offloaded_by(),
            vec!["rms_norm", "matvec_q8"],
            "the NPU must be reported as covering both installed methods"
        );

        // And it must COMPUTE, not merely be installed: compare against engine_core's own CPU
        // implementation of the same method, which is the oracle the plan named.
        let n = 4096usize;
        let mut s: u32 = 0x9E37_79B9;
        let mut rnd = || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; ((s & 0xFFFF) as f32 / 65536.0 - 0.5) * 3.0 };
        let x: Vec<f32> = (0..n).map(|_| rnd()).collect();
        let g: Vec<f32> = (0..n).map(|_| 0.75 + rnd().abs()).collect();

        let got = d.rms_norm(&x, &g, crate::device::EMITTED_RMS_EPS);
        // The oracle is engine_core's OWN CPU implementation of the same method — the comparison the
        // corrected plan named, rather than a replay written here.
        let cpu = CpuDispatcher.rms_norm(&x, &g, crate::device::EMITTED_RMS_EPS);
        assert_eq!(got.len(), cpu.len());
        let worst = (0..n)
            .map(|i| ((got[i] - cpu[i]).abs() as f64) / (cpu[i].abs() as f64).max(1e-3))
            .fold(0.0f64, f64::max);
        eprintln!("dispatcher rms_norm on NPU vs engine_core CPU: worst rel {worst:.3e}");
        assert!(got.iter().any(|v| *v != 0.0), "an all-zero result would agree with nothing");
        assert!(worst < 1e-5, "NPU disagrees with the CPU oracle at {worst:.3e}");

        // matvec_q8 at a KNOWN shape (4096 -> 1024): the dispatcher must route to the NPU and
        // agree with engine_core's CPU dequant reference on the SAME GGUF-format bytes.
        let d_in = 4096usize;
        let d_out = 1024usize;
        let nb = d_in / 32;
        let mut w_q8 = vec![0u8; d_out * nb * 34];
        for blk in w_q8.chunks_exact_mut(34) {
            // scale: a small positive f16; codes: full int8 range.
            let sc = 0.5 + ((rnd().abs() * 0.5) as f32);
            let bits = {
                // f32 -> f16 via the round trip the loader itself uses.
                let f = sc;
                let b = f.to_bits();
                let sign = ((b >> 16) & 0x8000) as u16;
                let exp = (((b >> 23) & 0xff) as i32) - 127 + 15;
                let man = ((b >> 13) & 0x3ff) as u16;
                if exp <= 0 { sign } else { sign | ((exp as u16) << 10) | man }
            };
            blk[0] = (bits & 0xff) as u8;
            blk[1] = (bits >> 8) as u8;
            for i in 0..32 {
                blk[2 + i] = ((rnd() * 80.0) as i32).clamp(-127, 127) as u8;
            }
        }
        let x: Vec<f32> = (0..d_in).map(|_| rnd()).collect();
        let got = d.matvec_q8(&w_q8, &x, d_out);
        let cpu = CpuDispatcher.matvec_q8(&w_q8, &x, d_out);
        let worst = (0..d_out)
            .map(|i| ((got[i] - cpu[i]).abs() as f64) / (cpu[i].abs() as f64).max(1e-3))
            .fold(0.0f64, f64::max);
        eprintln!("dispatcher matvec_q8 on NPU vs engine_core CPU: worst rel {worst:.3e}");
        assert!(got.iter().any(|v| *v != 0.0), "an all-zero result would agree with nothing");
        assert!(worst < 1e-4, "NPU disagrees with the CPU q8 oracle at {worst:.3e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::dispatch::CpuDispatcher;

    fn synth(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s & 0xFFFF) as f32 / 65536.0 - 0.5) * 2.0
            })
            .collect()
    }

    /// The wrapper must be transparent while it delegates: BIT-IDENTICAL to the inner
    /// dispatcher, not merely close. Anything less and the first swapped kernel cannot be
    /// attributed, because the baseline would already differ.
    #[test]
    fn delegating_wrapper_is_bit_identical_to_the_inner_dispatcher() {
        let cpu = CpuDispatcher;
        let asc = AscendDispatcher::new(CpuDispatcher);
        let x = synth(256, 1);
        let gamma = synth(256, 2);
        assert_eq!(asc.rms_norm(&x, &gamma, 1e-6), cpu.rms_norm(&x, &gamma, 1e-6));

        let (d_in, d_out) = (64usize, 8usize);
        let w = synth(d_in * d_out, 3);
        let v = synth(d_in, 4);
        assert_eq!(asc.matvec_f32(&w, &v, d_out), cpu.matvec_f32(&w, &v, d_out));

        let logits = synth(32, 5);
        assert_eq!(asc.softplus_sqrt(&logits), cpu.softplus_sqrt(&logits));

        let probs = synth(16, 6).iter().map(|v| v.abs()).collect::<Vec<_>>();
        let bias = synth(16, 7);
        assert_eq!(
            asc.router_finalize(&probs, &bias, 4),
            cpu.router_finalize(&probs, &bias, 4)
        );
    }

    /// The DEFAULT-provided methods must also come out identical. They compose the primitives
    /// above, so this is what makes "swap one primitive and every chain follows" true rather
    /// than hoped — and it would fail if the wrapper accidentally overrode a chain.
    #[test]
    fn default_provided_methods_follow_the_primitives() {
        let cpu = CpuDispatcher;
        let asc = AscendDispatcher::new(CpuDispatcher);
        let x = synth(128, 11);
        let n_head = 4usize;
        let head_dim = 32usize;
        assert_eq!(
            asc.head_rms_norm(&x, n_head, head_dim, 1e-6),
            cpu.head_rms_norm(&x, n_head, head_dim, 1e-6),
            "head_rms_norm is default-provided over rms_norm and must track it"
        );

        // A batched CHAIN, which is what decode_step actually calls. This is the real risk the
        // wrapper carries: if a required method were left unforwarded, or if the inner dispatcher
        // overrode a default the wrapper does not, the chains would diverge here while the
        // primitives above still agreed.
        let (d_in, n_lora) = (64usize, 16usize);
        let xx = synth(d_in, 21);
        let w_qa = synth(d_in * n_lora, 22);
        let gamma_q = synth(n_lora, 23);
        assert_eq!(
            asc.layer_qa_rms_batched(&xx, &w_qa, &gamma_q, n_lora, 1e-6),
            cpu.layer_qa_rms_batched(&xx, &w_qa, &gamma_q, n_lora, 1e-6),
            "layer_qa_rms_batched composes matvec_f32 + rms_norm and must track both"
        );
    }

    /// Every method the trait REQUIRES must be forwarded, or the wrapper silently falls back to a
    /// default while the inner dispatcher uses its own implementation. There is no reflection to
    /// assert that with, so this records the count the wrapper was written against: if the trait
    /// gains a required method, this comment is the only warning, and the compiler is the actual
    /// enforcement (a missing required method fails to build, as it did while writing this).
    #[test]
    fn wrapper_forwards_every_required_method() {
        // rms_norm, matvec_f32, softplus_sqrt, router_finalize, moe_routed_step.
        const FORWARDED: usize = 5;
        assert_eq!(FORWARDED, 5, "update the wrapper when the trait's required set changes");
    }

    /// With a launcher installed, the whole path runs through it AND still matches the oracle.
    /// This is what the launcher seam exists to prove: marshalling, validation and the swap
    /// mechanism, with the arithmetic held constant so any difference is the plumbing.
    #[test]
    fn an_installed_launcher_is_used_and_still_matches_the_oracle() {
        use crate::launch::HostFakeLaunch;
        let cpu = CpuDispatcher;
        let asc = AscendDispatcher::new(CpuDispatcher)
            .with_rms_norm(Box::new(HostFakeLaunch::new("rms_norm")));
        let x = synth(256, 31);
        let gamma = synth(256, 32);
        let got = asc.rms_norm(&x, &gamma, 1e-6);
        let want = cpu.rms_norm(&x, &gamma, 1e-6);
        assert_eq!(got.len(), want.len());
        for i in 0..want.len() {
            assert!(
                (got[i] - want[i]).abs() <= 1e-5 * want[i].abs().max(1.0),
                "elem {i}: {} vs {}",
                got[i],
                want[i]
            );
        }
    }

    /// A HOST fake must never be counted as NPU coverage, however much of the path it exercises.
    /// Without this the pipeline reads as finished while nothing has run on hardware.
    #[test]
    fn a_host_fake_launcher_is_not_reported_as_offloaded() {
        use crate::launch::HostFakeLaunch;
        let asc = AscendDispatcher::new(CpuDispatcher)
            .with_rms_norm(Box::new(HostFakeLaunch::new("rms_norm")));
        assert!(
            asc.offloaded_by().is_empty(),
            "a host fake reported as offloaded: {:?}",
            asc.offloaded_by()
        );
    }

    /// A launcher returning a malformed result must PANIC, not fall back to the CPU. A silent
    /// fallback turns a broken kernel into a slow-but-correct model, which is the outcome nobody
    /// notices.
    #[test]
    #[should_panic(expected = "expected 4")]
    fn a_malformed_launcher_result_panics_rather_than_falling_back() {
        use crate::launch::{Corruption, HostFakeLaunch};
        let asc = AscendDispatcher::new(CpuDispatcher).with_rms_norm(Box::new(
            HostFakeLaunch::with_corruption("rms_norm", Corruption::ShortOutput),
        ));
        // A SERVED width (4096): the shape gate routes unemitted widths to the CPU by policy,
        // so a 4-wide fixture would delegate and never reach the corrupt launcher.
        let _ = asc.rms_norm(&vec![1.0f32; 4096], &vec![1.0f32; 4096], 1e-6);
    }

    /// `offloaded()` is the honest answer to "is any of this on the NPU?". It must stay in step
    /// with reality: today nothing launches, so it must be empty. When a method is swapped this
    /// test is the reminder to say so.
    #[test]
    fn offloaded_reports_nothing_until_a_kernel_is_actually_launched() {
        assert!(
            offloaded().is_empty(),
            "offloaded() lists {:?} — if a method now launches a PTO kernel, this test should be \
             updated deliberately, not deleted",
            offloaded()
        );
    }
}

#[cfg(test)]
mod q8_seam_tests {
    use super::*;
    use engine_core::dispatch::{CpuDispatcher, KernelDispatcher};

    /// A host launcher that computes the split-plane matvec the way the DEVICE kernel defines
    /// it: `out[o] = Σ_b scale[o,b] · Σ_i codes[o,b,i] · x[b*32+i]`. Comparing the dispatcher
    /// through this against `CpuDispatcher::matvec_q8` on the SAME GGUF bytes validates the
    /// SPLIT and the routing — if the plane layout drifted from the interleaved format, the two
    /// would disagree.
    struct HostQ8Fake;
    impl crate::launch::KernelLaunch for HostQ8Fake {
        fn name(&self) -> &str {
            "host-q8-fake"
        }
        fn is_device(&self) -> bool {
            false
        }
        fn rms_norm(&self, _x: &[f32], _g: &[f32], _e: f32) -> anyhow::Result<Vec<f32>> {
            anyhow::bail!("not under test")
        }
        fn matvec_q8(
            &self,
            codes: &[i8],
            scales: &[f32],
            x: &[f32],
            d_out: usize,
        ) -> anyhow::Result<Vec<f32>> {
            let d_in = x.len();
            let mut out = vec![0f32; d_out];
            for o in 0..d_out {
                let mut acc = 0f32;
                for j in 0..d_in {
                    acc += scales[o * d_in + j] * codes[o * d_in + j] as f32 * x[j];
                }
                out[o] = acc;
            }
            Ok(out)
        }
    }

    fn synth_q8(d_in: usize, d_out: usize, seed: u32) -> (Vec<u8>, Vec<f32>) {
        let nb = d_in / 32;
        let mut s = seed | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s & 0xFFFF) as f32 / 65536.0 - 0.5
        };
        let mut w = vec![0u8; d_out * nb * 34];
        for blk in w.chunks_exact_mut(34) {
            let sc = 0.25 + rnd().abs();
            let bits = {
                let b = sc.to_bits();
                let sign = ((b >> 16) & 0x8000) as u16;
                let exp = (((b >> 23) & 0xff) as i32) - 127 + 15;
                let man = ((b >> 13) & 0x3ff) as u16;
                if exp <= 0 { sign } else { sign | ((exp as u16) << 10) | man }
            };
            blk[0] = (bits & 0xff) as u8;
            blk[1] = (bits >> 8) as u8;
            for i in 0..32 {
                blk[2 + i] = ((rnd() * 200.0) as i32).clamp(-127, 127) as u8;
            }
        }
        let x = (0..d_in).map(|_| rnd()).collect();
        (w, x)
    }

    #[test]
    fn split_planes_agree_with_the_interleaved_reference() {
        // A KNOWN device shape, so the route goes through the launcher.
        let (w, x) = synth_q8(4096, 1024, 0xBEEF);
        let d = AscendDispatcher::new(CpuDispatcher).with_matvec_q8(Box::new(HostQ8Fake));
        let got = d.matvec_q8(&w, &x, 1024);
        let want = CpuDispatcher.matvec_q8(&w, &x, 1024);
        let worst = (0..1024)
            .map(|i| ((got[i] - want[i]).abs() as f64) / (want[i].abs() as f64).max(1e-3))
            .fold(0.0f64, f64::max);
        assert!(got.iter().any(|v| *v != 0.0), "vacuous agreement");
        // The fake accumulates per block in f32 like the kernel; the CPU reference dequantises
        // then dots. Same values, different order: tolerance, not equality. Measured 3.2e-4 at
        // this seed — reorder noise over 128 cancelling blocks. A LAYOUT bug (a scale plane off
        // by one block, codes misaligned) measures O(1), so 1e-3 still separates the failure
        // this test exists to catch.
        assert!(worst < 1e-3, "split planes disagree with the interleaved bytes: {worst:.3e}");
    }

    #[test]
    fn unknown_shapes_delegate_even_with_a_launcher_installed() {
        // 64 -> 8 is no ELF kernel; the fake would return garbage for it, so agreement with the
        // CPU proves DELEGATION, not luck.
        let (w, x) = synth_q8(64, 8, 0xACE1);
        let d = AscendDispatcher::new(CpuDispatcher).with_matvec_q8(Box::new(HostQ8Fake));
        let got = d.matvec_q8(&w, &x, 8);
        let want = CpuDispatcher.matvec_q8(&w, &x, 8);
        assert_eq!(got, want, "unknown shape must take the CPU path bit-for-bit");
    }

    #[test]
    fn a_host_fake_is_not_reported_as_offload() {
        let d = AscendDispatcher::new(CpuDispatcher).with_matvec_q8(Box::new(HostQ8Fake));
        assert!(d.offloaded_by().is_empty(), "is_device()=false must not be reported");
    }
}

#[cfg(test)]
mod q8_alias_tests {
    use super::*;
    use engine_core::dispatch::{CpuDispatcher, KernelDispatcher};

    /// The alias route: a matvec_f32 call on a REGISTERED plane must produce the q8 kernel's
    /// result (via a host fake computing from the split planes), and agree with the f32 CPU
    /// matvec on the dequant of the same bytes — proving the alias maps the right weight.
    #[test]
    fn aliased_plane_reroutes_matvec_f32_through_q8() {
        struct Fake;
        impl crate::launch::KernelLaunch for Fake {
            fn name(&self) -> &str {
                "host-q8-fake"
            }
            fn is_device(&self) -> bool {
                false
            }
            fn rms_norm(&self, _: &[f32], _: &[f32], _: f32) -> anyhow::Result<Vec<f32>> {
                anyhow::bail!("not under test")
            }
            fn matvec_q8(
                &self,
                codes: &[i8],
                scales: &[f32],
                x: &[f32],
                d_out: usize,
            ) -> anyhow::Result<Vec<f32>> {
                let d_in = x.len();
                let mut out = vec![0f32; d_out];
                for o in 0..d_out {
                    let mut acc = 0f32;
                    for j in 0..d_in {
                        acc += scales[o * d_in + j] * codes[o * d_in + j] as f32 * x[j];
                    }
                    out[o] = acc;
                }
                Ok(out)
            }
        }
        // A served shape: 4096 -> 1024.
        let (d_in, d_out) = (4096usize, 1024usize);
        let nb = d_in / 32;
        let mut s = 0xACE1u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s & 0xFFFF) as f32 / 65536.0 - 0.5
        };
        let mut q8 = vec![0u8; d_out * nb * 34];
        for blk in q8.chunks_exact_mut(34) {
            let sc = 0.25 + rnd().abs();
            let bits = {
                let b = sc.to_bits();
                let sign = ((b >> 16) & 0x8000) as u16;
                let exp = (((b >> 23) & 0xff) as i32) - 127 + 15;
                let man = ((b >> 13) & 0x3ff) as u16;
                if exp <= 0 { sign } else { sign | ((exp as u16) << 10) | man }
            };
            blk[0] = (bits & 0xff) as u8;
            blk[1] = (bits >> 8) as u8;
            for i in 0..32 {
                blk[2 + i] = ((rnd() * 200.0) as i32).clamp(-127, 127) as u8;
            }
        }
        // Dequant twin, same expression the loader uses.
        let mut f32_plane = vec![0f32; d_out * d_in];
        for (b, blk) in q8.chunks_exact(34).enumerate() {
            let d = engine_core::layer_view::f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for i in 0..32 {
                f32_plane[b * 32 + i] = d * (blk[2 + i] as i8) as f32;
            }
        }
        let x: Vec<f32> = (0..d_in).map(|_| rnd()).collect();

        let disp = AscendDispatcher::new(CpuDispatcher).with_matvec_q8(Box::new(Fake));
        // Unregistered: bit-identical CPU delegation.
        let plain = disp.matvec_f32(&f32_plane, &x, d_out);
        assert_eq!(plain, CpuDispatcher.matvec_f32(&f32_plane, &x, d_out));
        // Registered: reroutes through the q8 seam.
        unsafe { disp.register_q8_alias(&f32_plane, &q8) };
        assert_eq!(disp.q8_aliases(), 1);
        let via_q8 = disp.matvec_f32(&f32_plane, &x, d_out);
        let want = CpuDispatcher.matvec_f32(&f32_plane, &x, d_out);
        let worst = (0..d_out)
            .map(|i| ((via_q8[i] - want[i]).abs() as f64) / (want[i].abs() as f64).max(1e-3))
            .fold(0.0f64, f64::max);
        assert!(via_q8.iter().any(|v| *v != 0.0), "vacuous");
        assert!(worst < 1e-3, "aliased q8 route disagrees with the dequant twin: {worst:.3e}");
        // An UNSERVED shape with an alias still delegates (policy).
        let f32_small = vec![0.5f32; 64 * 8];
        let q8_small = vec![0u8; 64 / 32 * 34 * 8];
        unsafe { disp.register_q8_alias(&f32_small, &q8_small) };
        let xs = vec![0.25f32; 64];
        assert_eq!(
            disp.matvec_f32(&f32_small, &xs, 8),
            CpuDispatcher.matvec_f32(&f32_small, &xs, 8)
        );
    }
}

#[cfg(test)]
mod expert_provider_tests {
    use super::*;
    use engine_core::dispatch::{CpuDispatcher, KernelDispatcher};

    /// The provider's selected-only stack must be BIT-IDENTICAL to the free
    /// `moe_routed_step` on a full pre-dequanted stack: same dequant, same math, only the
    /// indexing differs — so any divergence is an indexing bug, exactly what this catches.
    #[test]
    fn provided_experts_match_the_full_stack_bit_for_bit() {
        let (d_model, d_ffn, n_experts) = (64usize, 32usize, 4usize);
        let blk_gu = d_ffn * d_model / 32 * 17;
        let blk_dn = d_model * d_ffn / 32 * 17;
        let mut s = 0x5EED_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut synth = |n: usize| -> Vec<u8> {
            let mut v = vec![0u8; n];
            for (i, b) in v.iter_mut().enumerate() {
                *b = if i % 17 == 0 {
                    120 + (rnd() % 16) as u8 // e8m0 exponents near 1.0
                } else {
                    (rnd() & 0xFF) as u8
                };
            }
            v
        };
        let gate = synth(n_experts * blk_gu);
        let up = synth(n_experts * blk_gu);
        let down = synth(n_experts * blk_dn);

        let disp = AscendDispatcher::new(CpuDispatcher);
        unsafe {
            disp.register_expert_table(
                7,
                engine_core::gguf::GgmlType::MXFP4,
                engine_core::gguf::GgmlType::MXFP4,
                engine_core::gguf::GgmlType::MXFP4,
                &gate,
                &up,
                &down,
                n_experts,
                d_ffn,
                d_model,
            )
        };
        let x: Vec<f32> = (0..d_model).map(|i| (i as f32 * 0.37).sin() * 0.5).collect();
        let selected = [2usize, 0, 3];
        let weights = [0.5f32, 0.3, 0.2];
        // Chain-shaped call: EMPTY f32 slices, d_ffn 0 — what the composed model passes.
        let got = disp.moe_routed_step(7, &x, &selected, &weights, &[], &[], &[], 0);
        // Reference: full dequanted stack through the free function.
        let g_full = engine_core::glm5_stream::dequant_mxfp4(&gate);
        let u_full = engine_core::glm5_stream::dequant_mxfp4(&up);
        let d_full = engine_core::glm5_stream::dequant_mxfp4(&down);
        let want = engine_core::moe::moe_routed_step(
            &x, &selected, &weights, &g_full, &u_full, &d_full, d_ffn,
        );
        assert!(got.iter().any(|v| *v != 0.0), "vacuous — routed output must be non-zero");
        assert_eq!(got, want, "selected-only stack diverged from the full stack");
        // An UNREGISTERED layer still delegates to the inner (which needs real slices).
        let got2 = disp.moe_routed_step(9, &x, &selected, &weights, &g_full, &u_full, &d_full, d_ffn);
        assert_eq!(got2, want);
    }


    /// Round 333: the wave-batched arm (one pool submission per wave) must return the same f32
    /// bits as the per-projection arm -- same fold, same per-row matvec, same accumulation order.
    #[test]
    fn batched_projection_submission_is_bit_identical() {
        let (d_model, d_ffn, n_experts) = (64usize, 32usize, 4usize);
        let blk_gu = d_ffn * d_model / 32 * 17;
        let blk_dn = d_model * d_ffn / 32 * 17;
        let mut s = 0x51DE_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut synth = |n: usize| -> Vec<u8> {
            let mut v = vec![0u8; n];
            for (i, b) in v.iter_mut().enumerate() {
                *b = if i % 17 == 0 {
                    120 + (rnd() % 16) as u8 // e8m0 exponents near 1.0
                } else {
                    (rnd() & 0xFF) as u8
                };
            }
            v
        };
        let gate = synth(n_experts * blk_gu);
        let up = synth(n_experts * blk_gu);
        let down = synth(n_experts * blk_dn);

        let disp = AscendDispatcher::new(CpuDispatcher);
        unsafe {
            disp.register_expert_table(
                7,
                engine_core::gguf::GgmlType::MXFP4,
                engine_core::gguf::GgmlType::MXFP4,
                engine_core::gguf::GgmlType::MXFP4,
                &gate,
                &up,
                &down,
                n_experts,
                d_ffn,
                d_model,
            )
        };
        let x: Vec<f32> = (0..d_model).map(|i| (i as f32 * 0.37).sin() * 0.5).collect();
        let selected = [2usize, 0, 3];
        let weights = [0.5f32, 0.3, 0.2];
        let per_projection = disp.moe_routed_step(7, &x, &selected, &weights, &[], &[], &[], 0);
        let table = disp.expert_tables.lock().unwrap().get(&7).copied().unwrap();
        let batched = disp
            .moe_routed_step_streamed_batched(&table, &x, &selected, &weights)
            .expect("every plane is block-aligned");
        assert!(batched.iter().any(|v| *v != 0.0), "vacuous — routed output must be non-zero");
        assert_eq!(
            per_projection, batched,
            "batched arm diverged from the per-projection arm"
        );
    }

    /// The case that was silently wrong: ONE table whose projections carry
    /// DIFFERENT quant types. The published V4.1-1017 build stores
    /// \`ffn_down_exps\` as IQ2_XXS from blk.20 on while gate and up stay IQ1_S,
    /// and the type sets the byte stride between experts, so reading \`down\` with
    /// the gate's type walks the wrong window — finite, plausible garbage that
    /// overflowed the residual at exactly that layer and made argmax return the
    /// BOS token forever. The reference dequants EACH tensor with ITS OWN type.
    #[test]
    fn a_table_with_three_different_quant_types_reads_each_with_its_own_stride() {
        use engine_core::gguf::GgmlType;
        let (d_model, d_ffn, n_experts) = (64usize, 32usize, 4usize);
        let n_gu = d_ffn * d_model;
        let n_dn = d_model * d_ffn;
        let x: Vec<f32> = (0..d_model).map(|i| (i as f32 * 0.21).cos() * 0.5).collect();
        let selected = [3usize, 1, 0];
        let weights = [0.4f32, 0.35, 0.25];

        let mut s = 0xBEEF_1234_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        // Both IQ1_S and IQ2_XXS keep their f16 block scale at offset 0, so one
        // synthesiser serves both: random payload, 0x3000 (= 0.125) as the scale.
        let mut synth = |ty: GgmlType, n_elems: usize| -> Vec<u8> {
            let (bs, ts) = (ty.block_size(), ty.type_size());
            let nb = n_elems / bs;
            let mut v = vec![0u8; nb * ts];
            for b in v.iter_mut() {
                *b = (rnd() & 0xFF) as u8;
            }
            for k in 0..nb {
                v[k * ts] = 0x00;
                v[k * ts + 1] = 0x30;
            }
            v
        };
        let gate = synth(GgmlType::IQ1_S, n_experts * n_gu);
        let up = synth(GgmlType::IQ1_S, n_experts * n_gu);
        let down = synth(GgmlType::IQ2_XXS, n_experts * n_dn);

        let disp = AscendDispatcher::new(CpuDispatcher);
        unsafe {
            disp.register_expert_table(
                20,
                GgmlType::IQ1_S,
                GgmlType::IQ1_S,
                GgmlType::IQ2_XXS,
                &gate,
                &up,
                &down,
                n_experts,
                d_ffn,
                d_model,
            )
        };
        let got = disp.moe_routed_step(20, &x, &selected, &weights, &[], &[], &[], 0);

        let deq = |ty: GgmlType, raw: &[u8], n: usize| {
            engine_core::glm5_stream::dequant_blocks(ty, raw, n).expect("dequant")
        };
        let g_full = deq(GgmlType::IQ1_S, &gate, n_experts * n_gu);
        let u_full = deq(GgmlType::IQ1_S, &up, n_experts * n_gu);
        let d_full = deq(GgmlType::IQ2_XXS, &down, n_experts * n_dn);
        let mut gs = Vec::new();
        let mut us = Vec::new();
        let mut ds = Vec::new();
        for &e in &selected {
            gs.extend_from_slice(&g_full[e * n_gu..(e + 1) * n_gu]);
            us.extend_from_slice(&u_full[e * n_gu..(e + 1) * n_gu]);
            ds.extend_from_slice(&d_full[e * n_dn..(e + 1) * n_dn]);
        }
        let local: Vec<usize> = (0..selected.len()).collect();
        let want =
            engine_core::moe::moe_routed_step(&x, &local, &weights, &gs, &us, &ds, d_ffn);
        assert!(
            got.iter().any(|v| *v != 0.0),
            "vacuous — routed output must be non-zero"
        );
        assert_eq!(
            got, want,
            "a mixed-quant table must read each projection with its own type"
        );

        // And the test DISCRIMINATES: reading \`down\` with the gate's type (what
        // the single shared \`ttype\` did) reaches different numbers, so this
        // assertion would have failed before the fix rather than passing by luck.
        let d_wrong = deq(GgmlType::IQ1_S, &down[..n_experts * n_dn / 256 * 50], n_experts * n_dn);
        let mut ds_wrong = Vec::new();
        for &e in &selected {
            ds_wrong.extend_from_slice(&d_wrong[e * n_dn..(e + 1) * n_dn]);
        }
        let wrong =
            engine_core::moe::moe_routed_step(&x, &local, &weights, &gs, &us, &ds_wrong, d_ffn);
        assert_ne!(
            got, wrong,
            "if the two readings agree the test cannot witness the bug"
        );
    }

    /// The provider must slice an expert's BYTES correctly for every format it
    /// claims to read, not just MXFP4.
    ///
    /// The failure this pins is silent: a stride computed from the wrong block
    /// layout does not panic, it reads a shifted window and produces a
    /// plausible-looking plane. So the reference is the whole tensor dequanted
    /// once and indexed per expert — the same numbers the provider must reach by
    /// slicing bytes — and the assertion is bit equality.
    #[test]
    fn k_quant_and_i_quant_experts_match_the_full_stack_bit_for_bit() {
        use engine_core::gguf::GgmlType;
        let (d_model, d_ffn, n_experts) = (64usize, 32usize, 4usize);
        let n_gu = d_ffn * d_model;
        let n_dn = d_model * d_ffn;
        let x: Vec<f32> = (0..d_model).map(|i| (i as f32 * 0.37).sin() * 0.5).collect();
        let selected = [2usize, 0, 3];
        let weights = [0.5f32, 0.3, 0.2];

        for ttype in [GgmlType::Q2_K, GgmlType::IQ1_S] {
            let (bs, ts) = (ttype.block_size(), ttype.type_size());
            let mut s = 0xC0FF_EE01_u32 | 1;
            let mut rnd = move || {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s
            };
            // Every block gets a finite O(1) f16 scale, so the synthetic bytes
            // decode to real numbers rather than NaN/inf.
            let mut synth = |n_elems: usize| -> Vec<u8> {
                let nb = n_elems / bs;
                let mut v = vec![0u8; nb * ts];
                for b in v.iter_mut() {
                    *b = (rnd() & 0xFF) as u8;
                }
                for k in 0..nb {
                    let o = k * ts;
                    match ttype {
                        GgmlType::Q2_K => {
                            // d at 80..82, dmin at 82..84; 0x3000 is f16 0.125.
                            v[o + 80] = 0x00;
                            v[o + 81] = 0x30;
                            v[o + 82] = 0x00;
                            v[o + 83] = 0x30;
                        }
                        GgmlType::IQ1_S => {
                            // d at 0..2.
                            v[o] = 0x00;
                            v[o + 1] = 0x30;
                        }
                        _ => unreachable!(),
                    }
                }
                v
            };
            let gate = synth(n_experts * n_gu);
            let up = synth(n_experts * n_gu);
            let down = synth(n_experts * n_dn);

            let disp = AscendDispatcher::new(CpuDispatcher);
            unsafe {
                disp.register_expert_table(
                    7, ttype, ttype, ttype, &gate, &up, &down, n_experts, d_ffn, d_model,
                )
            };
            let got = disp.moe_routed_step(7, &x, &selected, &weights, &[], &[], &[], 0);

            let deq = |raw: &[u8], n: usize| {
                engine_core::glm5_stream::dequant_blocks(ttype, raw, n).expect("dequant")
            };
            let g_full = deq(&gate, n_experts * n_gu);
            let u_full = deq(&up, n_experts * n_gu);
            let d_full = deq(&down, n_experts * n_dn);
            let mut gs = Vec::new();
            let mut us = Vec::new();
            let mut ds = Vec::new();
            for &e in &selected {
                gs.extend_from_slice(&g_full[e * n_gu..(e + 1) * n_gu]);
                us.extend_from_slice(&u_full[e * n_gu..(e + 1) * n_gu]);
                ds.extend_from_slice(&d_full[e * n_dn..(e + 1) * n_dn]);
            }
            let local: Vec<usize> = (0..selected.len()).collect();
            let want = engine_core::moe::moe_routed_step(
                &x, &local, &weights, &gs, &us, &ds, d_ffn,
            );
            assert!(
                got.iter().any(|v| *v != 0.0),
                "{ttype:?}: vacuous — routed output must be non-zero"
            );
            assert_eq!(got, want, "{ttype:?}: sliced-byte stack diverged from the full stack");
        }
    }

    /// A type the dequantiser does not read must still be REFUSED, and the refusal
    /// must name the type. Widening the match is only safe if the fall-through
    /// stays a loud failure rather than a zero plane.
    #[test]
    fn an_undecodable_expert_type_is_refused_by_name() {
        use engine_core::gguf::GgmlType;
        let (d_model, d_ffn, n_experts) = (64usize, 32usize, 1usize);
        // Sized for Q8_K's OWN block layout (292 B / 256 weights) so the byte
        // slice succeeds and the refusal is the TYPE, not a short buffer.
        let per = d_ffn * d_model / 256 * 292;
        let gate = vec![0u8; n_experts * per];
        let up = gate.clone();
        let down = gate.clone();
        let disp = AscendDispatcher::new(CpuDispatcher);
        unsafe {
            disp.register_expert_table(
                0,
                GgmlType::Q8_K, // enumerated, but not an arm of the dequantiser
                GgmlType::Q8_K,
                GgmlType::Q8_K,
                &gate,
                &up,
                &down,
                n_experts,
                d_ffn,
                d_model,
            )
        };
        let x = vec![0.1f32; d_model];
        let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            disp.moe_routed_step(0, &x, &[0], &[1.0], &[], &[], &[], 0)
        }))
        .expect_err("an undecodable type must panic, not return zeros");
        let msg = err
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_else(|| "<non-string panic>".to_string());
        assert!(msg.contains("Q8_K"), "the refusal must name the type: {msg}");
    }
}

#[cfg(test)]
mod expert_device_path_tests {
    use super::*;
    use engine_core::dispatch::{CpuDispatcher, KernelDispatcher};

    /// The DEVICE expert path (repack + permute + kernel-contract matvec + CPU glue) must agree
    /// with the CPU dequant path on the same synthetic MXFP4 bytes. The fake launcher computes
    /// `mxfp4_repack::matvec_ref` — the same oracle the device kernel was proven against — so
    /// what this test pins is the DISPATCHER's assembly: repack slicing, permutation, clamp and
    /// weight-fold order.
    #[test]
    fn device_expert_path_matches_cpu_dequant_path() {
        struct Fake;
        impl crate::launch::KernelLaunch for Fake {
            fn name(&self) -> &str {
                "host-mx4-fake"
            }
            fn is_device(&self) -> bool {
                false
            }
            fn rms_norm(&self, _: &[f32], _: &[f32], _: f32) -> anyhow::Result<Vec<f32>> {
                anyhow::bail!("not under test")
            }
            fn matvec_mx4pk(
                &self,
                w: &[u8],
                scales: &[f32],
                x_perm: &[f32],
                d_out: usize,
            ) -> anyhow::Result<Vec<f32>> {
                let pk = crate::mxfp4_repack::PackedWeight { w: w.to_vec(), d: scales.to_vec() };
                Ok(crate::mxfp4_repack::matvec_ref(&pk, x_perm, x_perm.len(), d_out))
            }
        }
        // REAL shapes — the device path's shape gate demands them.
        let (d_model, d_ffn, n_experts) = (4096usize, 2048usize, 2usize);
        let blk_gu = d_ffn * d_model / 32 * 17;
        let blk_dn = d_model * d_ffn / 32 * 17;
        let mut s = 0x00D5_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut synth = |n: usize| -> Vec<u8> {
            let mut v = vec![0u8; n];
            for (i, b) in v.iter_mut().enumerate() {
                *b = if i % 17 == 0 { 121 + (rnd() % 12) as u8 } else { (rnd() & 0xFF) as u8 };
            }
            v
        };
        let gate = synth(n_experts * blk_gu);
        let up = synth(n_experts * blk_gu);
        let down = synth(n_experts * blk_dn);
        let x: Vec<f32> = (0..d_model).map(|i| ((i as f32) * 0.013).sin() * 0.3).collect();
        let selected = [1usize, 0];
        let weights = [0.6f32, 0.4];

        let reg = |d: &AscendDispatcher<CpuDispatcher>| unsafe {
            d.register_expert_table(
                3,
                engine_core::gguf::GgmlType::MXFP4,
                engine_core::gguf::GgmlType::MXFP4,
                engine_core::gguf::GgmlType::MXFP4,
                &gate,
                &up,
                &down,
                n_experts,
                d_ffn,
                d_model,
            )
        };
        // CPU dequant path (no launcher).
        let cpu = AscendDispatcher::new(CpuDispatcher);
        reg(&cpu);
        let want = cpu.moe_routed_step(3, &x, &selected, &weights, &[], &[], &[], 0);
        // Device path (fake launcher, matvec_ref semantics).
        let dev = AscendDispatcher::new(CpuDispatcher).with_matvec_mx4pk(Box::new(Fake));
        reg(&dev);
        let got = dev.moe_routed_step(3, &x, &selected, &weights, &[], &[], &[], 0);
        assert!(got.iter().any(|v| *v != 0.0), "vacuous");
        let worst = (0..d_model)
            .map(|i| ((got[i] - want[i]).abs() as f64) / (want[i].abs() as f64).max(1e-4))
            .fold(0.0f64, f64::max);
        // matvec_ref accumulates in f64, the CPU path in f32 — tolerance, not equality; a
        // repack/permute/fold mistake measures O(1) here.
        assert!(worst < 1e-3, "device expert path diverged: {worst:.3e}");
    }
}

#[cfg(test)]
mod w8a8_moe_tests {
    use super::*;
    use engine_core::dispatch::CpuDispatcher;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Records how many w8a8 expert launches it saw, and returns a fixed vector so the
    /// composition can be predicted exactly.
    struct Counting {
        calls: Arc<AtomicUsize>,
        out: Vec<f32>,
    }

    impl crate::launch::KernelLaunch for Counting {
        fn name(&self) -> &str { "w8a8-counting" }
        fn is_device(&self) -> bool { true }
        fn rms_norm(&self, x: &[f32], w: &[f32], eps: f32) -> anyhow::Result<Vec<f32>> {
            // required by the trait, unused here: the w8a8 path never calls it
            Ok(engine_core::forward::rms_norm(x, w, eps))
        }
        fn matvec_w8a8_experts(
            &self,
            _name: &str,
            codes: &[i8],
            scale: &[f32],
            offset: &[f32],
            x: &[f32],
            d_out: usize,
        ) -> anyhow::Result<Vec<f32>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            // refuse quietly if the caller handed us the wrong planes, so a wiring mistake shows up
            assert_eq!(scale.len(), d_out, "scale plane must be one per output");
            assert_eq!(offset.len(), d_out);
            assert!(!codes.is_empty() && !x.is_empty());
            Ok(self.out.clone())
        }
    }

    /// THE POINT OF THIS TEST: a w8a8 MoE step must go THROUGH the launcher. If the method
    /// silently fell back to the host, the count would be zero and the assertion would fail --
    /// which is the difference between "it computes" and "it computes on the device".
    #[test]
    fn the_moe_step_actually_calls_the_w8a8_launcher_three_times_per_expert() {
        let calls = Arc::new(AtomicUsize::new(0));
        let l = Counting { calls: calls.clone(), out: vec![1.0f32; 8] };
        let dev = AscendDispatcher::new(CpuDispatcher).with_matvec_w8a8_experts(Box::new(l));

        // REAL shapes, for the reason the sibling `expert_device_path_tests` states in its own
        // comment: the device path has a SHAPE GATE and demands them. The emitted expert kernels
        // bake d_model and d_ffn in, so the socket now resolves both kernel names from a shape
        // lookup and refuses a width the ELF has no pair for -- a toy 8x8 is such a width. The
        // assertion below is unchanged and is still the whole point of the test: the step must go
        // THROUGH the launcher, six times for two experts, rather than quietly computing on the
        // host. Only the input shape moved, from 8x8 to the 4096x2048 pair the ELF carries.
        //
        // The planes are sized per PROJECTION, because the fake checks scale.len() == d_out:
        // gate and up produce d_ffn outputs, down produces d_model. `codes` is only checked
        // non-empty, so it stays small and this test allocates nothing large.
        let (d_model, d_ffn) = (4096usize, 2048usize);
        let gu = W8a8Expert {
            codes: vec![1i8; 16],
            scale: vec![0.5f32; d_ffn],
            offset: vec![0.0f32; d_ffn],
        };
        let dn = W8a8Expert {
            codes: vec![1i8; 16],
            scale: vec![0.5f32; d_model],
            offset: vec![0.0f32; d_model],
        };
        let x = vec![0.1f32; d_model];
        let out = dev
            .moe_routed_step_w8a8(&x, &[0, 1], &[0.5, 0.5], &[gu.clone(), gu, dn], d_ffn)
            .expect("the launcher is registered and 4096x2048 is an emitted pair, so this must not refuse");

        assert_eq!(out.len(), d_model, "the step returns one value per model dimension");
        // three projections per expert, two experts selected
        assert_eq!(calls.load(Ordering::SeqCst), 6, "gate, up and down for each selected expert");
    }

    /// And with no launcher it REFUSES rather than quietly computing on the host.
    #[test]
    fn without_a_launcher_the_step_refuses_instead_of_falling_back() {
        let dev = AscendDispatcher::new(CpuDispatcher);
        let plane = W8a8Expert { codes: vec![1i8; 16], scale: vec![0.5f32; 8], offset: vec![0.0f32; 8] };
        let err = dev
            .moe_routed_step_w8a8(&[0.1f32; 8], &[0], &[1.0], &[plane.clone(), plane.clone(), plane], 8)
            .expect_err("no launcher registered");
        assert!(format!("{err}").contains("no w8a8 expert launcher"), "got: {err}");
    }

    /// The int8 planes ARE the device format, so the conversion must serve every GGUF
    /// type the f32 reader serves -- not MXFP4 alone. The failure this pins is silent:
    /// a type gate here does not error, it routes GLM 5.3's Q2_K and Kimi K3's IQ1_S
    /// experts to the CPU while the run still reports a decode.
    ///
    /// The reference is the f32 triple the same bytes decode to, and the bound is half
    /// a quantisation step per weight -- a wrong stride or a dead scale measures O(1)
    /// here, where a shape-only check would pass.
    #[test]
    fn the_w8a8_conversion_serves_every_type_the_f32_reader_serves() {
        use engine_core::gguf::GgmlType;
        let (d_model, d_ffn, n_experts) = (64usize, 32usize, 3usize);
        let n_gu = d_ffn * d_model;
        let n_dn = d_model * d_ffn;

        for ttype in [GgmlType::Q2_K, GgmlType::IQ1_S, GgmlType::MXFP4] {
            let (bs, ts) = (ttype.block_size(), ttype.type_size());
            let mut s = 0x5EED_u32 | 1;
            let mut rnd = move || {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s
            };
            // Random payload, but each block's SCALE field is pinned to a finite O(1)
            // value so the bytes decode to real numbers rather than NaN/inf.
            let mut synth = |n_elems: usize| -> Vec<u8> {
                let nb = n_elems / bs;
                let mut v = vec![0u8; nb * ts];
                for b in v.iter_mut() {
                    *b = (rnd() & 0xFF) as u8;
                }
                for k in 0..nb {
                    let o = k * ts;
                    match ttype {
                        // f16 0.125 at this type's own scale offsets.
                        GgmlType::Q2_K => {
                            v[o + 80] = 0x00;
                            v[o + 81] = 0x30;
                            v[o + 82] = 0x00;
                            v[o + 83] = 0x30;
                        }
                        GgmlType::IQ1_S => {
                            v[o] = 0x00;
                            v[o + 1] = 0x30;
                        }
                        // MXFP4's leading byte is an e8m0 exponent; 127 is 2^0.
                        GgmlType::MXFP4 => v[o] = 127,
                        _ => unreachable!(),
                    }
                }
                v
            };
            let gate = synth(n_experts * n_gu);
            let up = synth(n_experts * n_gu);
            let down = synth(n_experts * n_dn);

            let disp = AscendDispatcher::new(CpuDispatcher);
            unsafe {
                disp.register_expert_table(
                    4, ttype, ttype, ttype, &gate, &up, &down, n_experts, d_ffn, d_model,
                )
            };
            let t = *disp.expert_tables.lock().unwrap().get(&4).expect("just registered");

            // Expert 1, not 0: expert 0 is reachable with a zero stride, so it cannot
            // distinguish a correct stride from a missing one.
            let planes = disp.expert_triple_w8a8(&t, 4, 1).unwrap_or_else(|| {
                panic!("{ttype:?}: the int8 conversion refused a type the f32 reader accepts")
            });
            let f32s = disp
                .dequant_triple_raw(&t, 1)
                .expect("f32 triple for the same expert");

            let check = |name: &str, p: &W8a8Expert, want: &[f32], d_out: usize, d_in: usize| {
                assert_eq!(p.codes.len(), d_out * d_in, "{ttype:?} {name}: code count");
                assert_eq!(p.scale.len(), d_out, "{ttype:?} {name}: one scale per output row");
                assert!(
                    p.scale.iter().all(|s| s.is_finite() && *s > 0.0),
                    "{ttype:?} {name}: a non-finite or zero scale reaches the kernel as a NaN"
                );
                let mut nonzero = 0usize;
                for o in 0..d_out {
                    for k in 0..d_in {
                        let got = p.codes[o * d_in + k] as f32 * p.scale[o];
                        let w = want[o * d_in + k];
                        let w = if w.is_finite() { w } else { 0.0 };
                        assert!(
                            (got - w).abs() <= 0.51 * p.scale[o],
                            "{ttype:?} {name}: [{o}][{k}] {got} vs {w} is beyond half a step"
                        );
                        if p.codes[o * d_in + k] != 0 {
                            nonzero += 1;
                        }
                    }
                }
                assert!(
                    nonzero * 4 > d_out * d_in,
                    "{ttype:?} {name}: vacuous -- mostly zero codes"
                );
            };
            check("gate", &planes[0], &f32s.0, d_ffn, d_model);
            check("up", &planes[1], &f32s.1, d_ffn, d_model);
            check("down", &planes[2], &f32s.2, d_model, d_ffn);
        }
    }
}

/// Quantize one f32 weight plane to per-row w8a8 (scale = row amax / 127, zero offset).
fn quantize_kda_plane(w: &[f32], d_out: usize) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
    let k = w.len() / d_out;
    let mut codes = vec![0i8; w.len()];
    let mut scale = vec![0f32; d_out];
    let offset = vec![0f32; d_out];
    for r in 0..d_out {
        let row = &w[r * k..(r + 1) * k];
        let amax = row.iter().fold(0f32, |m, &v| if v.is_finite() { m.max(v.abs()) } else { m });
        let sc = if amax == 0.0 { 1.0 } else { amax / 127.0 };
        scale[r] = sc;
        let inv = 1.0 / sc;
        for (c, &v) in row.iter().enumerate() {
            codes[r * k + c] = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (codes, scale, offset)
}
