//! GLM-5.2 (`glm-dsa`) **streaming** weight source + forward — Phase 1b.
//!
//! Phase 0/1a proved the architecture (`glm5_ref`, cos=1.0 vs mlx-lm) and the
//! real-GGUF *config* port (`DefaultsGlm5::from_gguf`). This module runs the
//! actual ~226 GB `unsloth/GLM-5.2-GGUF` (UD-IQ1_S, 6 shards) by **streaming
//! weights from SSD** rather than materializing everything in RAM:
//!
//!   * Every shard is `mmap`-ed `MAP_SHARED` (clean, file-backed, reclaimable —
//!     the OS page cache *is* the SSD stream; same mechanism as the
//!     `DS4_SSD_STREAM` residency used for the 433 GB PRO model, here on the CPU
//!     side instead of GPU-pinned).
//!   * Tensors are dequantized to f32 **on demand**, one at a time, and dropped
//!     after use. For MoE we dequantize only the **top-k selected experts**
//!     (the union over the prefill tokens), never the full 256-expert tensor.
//!
//! The forward is the same math as `glm5_ref` (validated byte/cos-exact on the
//! tiny config) but pulls weights from a [`ShardedGguf`] instead of an eager
//! HashMap. Gated behind GLM-5.2; does NOT touch DS4-V4-Flash.
//!
//! GGUF tensor names → mlx roles: the GGUF stores `blk.N.attn_q_a.weight`,
//! `attn_kv_a_mqa`, split `attn_k_b`/`attn_v_b`, `ffn_*_exps`, indexer
//! `indexer.attn_q_b`/`attn_k`/`k_norm`/`proj`, etc. (see `gguf::classify_tensor`).
//! [`gguf_name`] maps each logical weight this forward needs to its GGUF name.

#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};

use crate::dispatch::KernelDispatcher;
use crate::gguf::{GgmlType, GgufFile};
use crate::glm5_ref::{
    group_expert_select, layer_norm, linear, rms_norm, rope_apply, swiglu_mlp, DefaultsGlm5,
    LayerType,
};
use crate::layer_view::{f16_bits_to_f32, MmapSource};

include!("glm5_iq_grids.rs");

// ============================ multi-shard mmap =============================

struct Shard {
    gguf: GgufFile,
    mmap: MmapSource,
}

/// A located tensor: which shard, and the metadata to slice + dequant it.
#[derive(Clone)]
pub struct StreamHandle {
    pub shard: usize,
    pub ttype: GgmlType,
    pub dims: Vec<u64>,
    pub abs_offset: u64,
    pub byte_size: u64,
}

impl StreamHandle {
    pub fn n_elems(&self) -> u64 {
        self.dims.iter().product()
    }
}

// ── DS4_GLM_PROF: per-decode-step weight-cost profiler ───────────────────────
// Splits each dequant call into READ (mmap page-in / memory touch) vs DEQUANT
// (IQ1_S→f32 CPU). decode_step_metal resets at the top + reports at the bottom;
// the remainder (step_total − read − dequant) is GPU + host glue.
use std::cell::Cell;
thread_local! {
    static PROF_READ_NS: Cell<u128> = const { Cell::new(0) };
    static PROF_DEQ_NS: Cell<u128> = const { Cell::new(0) };
    static PROF_BYTES: Cell<u64> = const { Cell::new(0) };
    static PROF_CALLS: Cell<u64> = const { Cell::new(0) };
    static PROF_GPU_NS: Cell<u128> = const { Cell::new(0) };
    static PROF_GPU_CALLS: Cell<u64> = const { Cell::new(0) };
}
/// Accumulate one GPU commit+wait (ns) — called from `commit_wait_traced` so the
/// profiler can split GPU dispatch (latency × count) out of "GPU/glue".
pub fn glm_prof_add_gpu(ns: u128) {
    if glm_prof_on() {
        PROF_GPU_NS.with(|c| c.set(c.get() + ns));
        PROF_GPU_CALLS.with(|c| c.set(c.get() + 1));
    }
}
/// (gpu_ms, gpu_calls) accumulated since reset.
pub fn glm_prof_gpu() -> (f64, u64) {
    (
        PROF_GPU_NS.with(|c| c.get()) as f64 / 1e6,
        PROF_GPU_CALLS.with(|c| c.get()),
    )
}

thread_local! {
    // op-label → (count, total_ns) for the per-op GPU breakdown (DS4_GLM_PROF).
    static PROF_GPU_LABELS: std::cell::RefCell<std::collections::HashMap<String, (u64, u128)>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}
/// Labeled GPU commit+wait — same as `glm_prof_add_gpu` plus a per-`label` tally so
/// the profiler can rank WHICH ops own the GPU-dispatch time.
pub fn glm_prof_add_gpu_labeled(label: &str, ns: u128) {
    if glm_prof_on() {
        PROF_GPU_NS.with(|c| c.set(c.get() + ns));
        PROF_GPU_CALLS.with(|c| c.set(c.get() + 1));
        PROF_GPU_LABELS.with(|m| {
            let mut m = m.borrow_mut();
            let e = m.entry(label.to_string()).or_insert((0, 0));
            e.0 += 1;
            e.1 += ns;
        });
    }
}
/// Per-op GPU breakdown `(label, count, ms)` sorted by descending total time.
pub fn glm_prof_gpu_breakdown() -> Vec<(String, u64, f64)> {
    PROF_GPU_LABELS.with(|m| {
        let mut v: Vec<(String, u64, f64)> = m
            .borrow()
            .iter()
            .map(|(k, (c, ns))| (k.clone(), *c, *ns as f64 / 1e6))
            .collect();
        v.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        v
    })
}

thread_local! {
    static PROF_ALLOC_NS: Cell<u128> = const { Cell::new(0) };
    static PROF_UPLOAD_NS: Cell<u128> = const { Cell::new(0) };
    static PROF_READBACK_NS: Cell<u128> = const { Cell::new(0) };
}
/// Split host-glue: time spent in output-buffer ALLOC vs input UPLOAD vs READBACK.
pub fn glm_prof_add_alloc(ns: u128) {
    if glm_prof_on() {
        PROF_ALLOC_NS.with(|c| c.set(c.get() + ns));
    }
}
pub fn glm_prof_add_upload(ns: u128) {
    if glm_prof_on() {
        PROF_UPLOAD_NS.with(|c| c.set(c.get() + ns));
    }
}
pub fn glm_prof_add_readback(ns: u128) {
    if glm_prof_on() {
        PROF_READBACK_NS.with(|c| c.set(c.get() + ns));
    }
}
/// (alloc_ms, upload_ms, readback_ms) since reset.
pub fn glm_prof_bufmgmt() -> (f64, f64, f64) {
    (
        PROF_ALLOC_NS.with(|c| c.get()) as f64 / 1e6,
        PROF_UPLOAD_NS.with(|c| c.get()) as f64 / 1e6,
        PROF_READBACK_NS.with(|c| c.get()) as f64 / 1e6,
    )
}
pub fn glm_prof_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DS4_GLM_PROF").is_ok())
}
pub fn glm_prof_reset() {
    PROF_READ_NS.with(|c| c.set(0));
    PROF_DEQ_NS.with(|c| c.set(0));
    PROF_BYTES.with(|c| c.set(0));
    PROF_CALLS.with(|c| c.set(0));
    PROF_GPU_NS.with(|c| c.set(0));
    PROF_GPU_CALLS.with(|c| c.set(0));
    PROF_GPU_LABELS.with(|m| m.borrow_mut().clear());
    PROF_ALLOC_NS.with(|c| c.set(0));
    PROF_UPLOAD_NS.with(|c| c.set(0));
    PROF_READBACK_NS.with(|c| c.set(0));
}
/// The IQ1_S grid table (2048 × u64, each = 8 packed int8 grid values), for the
/// GPU inline-dequant matvec kernel to upload as a constant buffer. Verbatim ggml.
pub fn iq1s_grid() -> &'static [u64; 2048] {
    iq1s_grid_tbl()
}

/// IQ2_XXS grid (256 × u64, 8 packed int8 lattice points each) for the GPU
/// inline-dequant matvec kernel. Verbatim ggml.
pub fn iq2xxs_grid() -> &'static [u64; 256] {
    iq2xxs_grid_tbl()
}

/// IQ3_XXS grid (256 × u32, 4 packed int8 lattice points each) for the GPU
/// inline-dequant matvec kernel. Verbatim ggml.
pub fn iq3xxs_grid() -> &'static [u32; 256] {
    iq3xxs_grid_tbl()
}

/// ggml ksigns table (128 × u8) — sign-bit lookup shared by IQ2_XXS/IQ3_XXS.
pub fn iq_ksigns() -> &'static [u8; 128] {
    &KSIGNS_IQ2XS_RAW
}

/// Returns (read_ms, dequant_ms, bytes_read, n_calls) accumulated since reset.
pub fn glm_prof_report() -> (f64, f64, u64, u64) {
    (
        PROF_READ_NS.with(|c| c.get()) as f64 / 1e6,
        PROF_DEQ_NS.with(|c| c.get()) as f64 / 1e6,
        PROF_BYTES.with(|c| c.get()),
        PROF_CALLS.with(|c| c.get()),
    )
}

/// All shards of a split GGUF, plus a unified tensor lookup keyed by GGUF name.
pub struct ShardedGguf {
    shards: Vec<Shard>,
    by_name: HashMap<String, StreamHandle>,
    /// ROUND 460: every tensor name whose VALUES were actually dequantised.
    ///
    /// WHY THIS EXISTS. Three divergences in a row were found by numbers, never by
    /// reading: the `1/sqrt(d)` output scale (454), the convolution's tap order and
    /// tap layout (456), and the output norm's weight, which was a placeholder of
    /// ones while `kda_o_norm.weight` sat in the checkpoint unread (459). They share
    /// one shape: **each was IN BOUNDS and FINITE under the wrong reading**, so every
    /// check that existed passed, and six line-by-line passes over the same sixty
    /// lines went past each one.
    ///
    /// A tensor the file DECLARES and the code never ASKS FOR is the cheapest signal
    /// of that class, and it needs no oracle. It is not proof of a defect -- a
    /// checkpoint may carry tensors an architecture does not use -- but it turns a
    /// silent skip into a question.
    ///
    /// A shape query (`dims_of`, `contains`) is deliberately NOT a read: asking how
    /// wide a tensor is does not consume its values, and counting it as a read is
    /// exactly how `kda_o_norm` would have stayed invisible.
    read_names: std::sync::Mutex<std::collections::HashSet<String>>,
}

/// Which of `declared` carry `prefix` but are absent from `read`.
///
/// Split out from [`ShardedGguf::declared_but_unread`] so it is testable without a
/// checkpoint: `ShardedGguf` can only be built by mmapping real shards.
pub fn unread_with_prefix<'a>(
    declared: impl Iterator<Item = &'a str>,
    read: &std::collections::HashSet<String>,
    prefix: &str,
) -> Vec<String> {
    let mut out: Vec<String> = declared
        .filter(|n| n.starts_with(prefix) && !read.contains(*n))
        .map(|n| n.to_string())
        .collect();
    out.sort();
    out
}

impl ShardedGguf {
    /// Open a split GGUF given any shard path (`…-00001-of-000NN.gguf` is
    /// canonical). Discovers sibling shards from the filename's `-of-` count.
    pub fn open(first_shard: &Path) -> Result<Self> {
        Self::open_paths(&discover_shards(first_shard)?)
    }

    pub fn open_paths(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            bail!("ShardedGguf: no shard paths");
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut by_name: HashMap<String, StreamHandle> = HashMap::new();
        for (si, p) in paths.iter().enumerate() {
            let gguf = GgufFile::open(p).with_context(|| format!("open shard {}", p.display()))?;
            let mmap =
                MmapSource::open(p).with_context(|| format!("mmap shard {}", p.display()))?;
            for t in &gguf.tensors {
                by_name.insert(
                    t.name.clone(),
                    StreamHandle {
                        shard: si,
                        ttype: t.ttype,
                        dims: t.dims.clone(),
                        abs_offset: gguf.tensor_data_offset + t.offset,
                        byte_size: gguf.tensor_byte_size(t),
                    },
                );
            }
            shards.push(Shard { gguf, mmap });
        }
        Ok(ShardedGguf {
            shards,
            by_name,
            read_names: std::sync::Mutex::new(std::collections::HashSet::new()),
        })
    }

    pub fn meta_gguf(&self) -> &GgufFile {
        &self.shards[0].gguf
    }
    /// Tensor names starting with `prefix` that this run never dequantised.
    ///
    /// ROUND 460. Empty is the expected answer for a block the code fully consumes;
    /// a non-empty answer names a tensor the architecture either does not use or
    /// SILENTLY SKIPS. `kda_o_norm.weight` was the second kind for sixteen rounds.
    pub fn declared_but_unread(&self, prefix: &str) -> Vec<String> {
        let read = match self.read_names.lock() {
            Ok(s) => s.clone(),
            Err(_) => return Vec::new(),
        };
        unread_with_prefix(self.by_name.keys().map(|s| s.as_str()), &read, prefix)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }
    /// Release the pages of every tensor whose name starts with `prefix`, back to the OS.
    ///
    /// WHY: the shards are mmapped `MAP_SHARED` and the OS page cache is the stream. That is free while the working set fits
    /// in RAM; Kimi K3's ten shards are ~200 GB, so past a few blocks the cache evicts what the NEXT block needs and every
    /// block re-reads from the SSD. Measured growth: 100s per block at block 1, 172s at 3, 327s at 4.
    ///
    /// `MADV_DONTNEED` on file-backed shared pages drops them without losing data -- the file is the backing store, so a
    /// later read faults them back. Called between blocks with `blk.N.` it keeps only the block being computed resident.
    ///
    /// Returns the bytes advised, so a caller can report what it released rather than assume it worked.
    pub fn advice_release_prefix(&self, prefix: &str) -> u64 {
        #[cfg(unix)]
        {
            const PAGE: usize = 4096;
            let mut released = 0u64;
            for (name, h) in &self.by_name {
                if !name.starts_with(prefix) {
                    continue;
                }
                let shard = &self.shards[h.shard];
                let base = shard.mmap.as_slice().as_ptr() as usize;
                let start = base + h.abs_offset as usize;
                // madvise needs a page-aligned start; the LENGTH may end anywhere.
                let aligned = start & !(PAGE - 1);
                let len = (start + h.byte_size as usize).saturating_sub(aligned);
                // SAFETY: the range lies inside a mapping this struct owns and keeps alive for its lifetime.
                let rc = unsafe {
                    libc::madvise(aligned as *mut libc::c_void, len, libc::MADV_DONTNEED)
                };
                if rc == 0 {
                    released += h.byte_size;
                }
            }
            released
        }
        #[cfg(not(unix))]
        {
            let _ = prefix;
            0
        }
    }

    pub fn handle(&self, name: &str) -> Option<&StreamHandle> {
        self.by_name.get(name)
    }

    /// The tensor's raw stored bytes, in whatever quantised layout the file uses.
    ///
    /// Public because an INDEPENDENT implementation can only be compared against
    /// this one on the same input, and the input is the stored bytes — handing
    /// back dequantised values would compare the two readers on this one's
    /// output instead.
    pub fn bytes_of(&self, name: &str) -> Result<&[u8]> {
        let h = self
            .handle(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
        self.bytes_for(h)
    }
    pub fn n_tensors(&self) -> usize {
        self.by_name.len()
    }

    /// All tensor names whose name contains `substr` (debug: MTP/nextn discovery).
    pub fn names_containing(&self, substr: &str) -> Vec<String> {
        let mut v: Vec<String> = self
            .by_name
            .keys()
            .filter(|k| k.contains(substr))
            .cloned()
            .collect();
        v.sort();
        v
    }

    /// Correct config fields that `DefaultsGlm5::from_gguf` can only guess from
    /// shard-0 metadata (which carries NO tensor-info in a gguf-split set).
    /// In particular `qk_nope_head_dim` = `attn_k_b` dim[0] (=192 for the real
    /// model; the meta-only fallback wrongly returns key_length_mla=256).
    pub fn fixup_config(&self, cfg: &mut DefaultsGlm5) {
        // find any layer's attn_k_b to read qk_nope from its fastest dim.
        for l in 0..cfg.num_hidden_layers {
            let n = gguf_name(l, "k_b");
            if let Some(h) = self.handle(&n) {
                if let Some(&d0) = h.dims.first() {
                    cfg.qk_nope_head_dim = d0 as usize;
                    return;
                }
            }
        }
    }

    /// Dims of a tensor by GGUF name (for layout-sensitive code).
    pub fn dims_of(&self, name: &str) -> Option<&[u64]> {
        self.handle(name).map(|h| h.dims.as_slice())
    }

    fn bytes_for(&self, h: &StreamHandle) -> Result<&[u8]> {
        let slice = self.shards[h.shard].mmap.as_slice();
        let start = h.abs_offset as usize;
        let end = start
            .checked_add(h.byte_size as usize)
            .ok_or_else(|| anyhow!("byte_size overflow"))?;
        if end > slice.len() {
            bail!(
                "tensor byte range {}..{} out of shard {} size {}",
                start,
                end,
                h.shard,
                slice.len()
            );
        }
        Ok(&slice[start..end])
    }

    /// Dequant + (when DS4_GLM_PROF) split the cost into READ (force the mmap
    /// page-in via a per-page touch) vs DEQUANT (warm IQ1_S→f32 CPU).
    fn dequant_timed(&self, ttype: GgmlType, bytes: &[u8], n_elems: usize) -> Result<Vec<f32>> {
        if !glm_prof_on() {
            return dequant_blocks(ttype, bytes, n_elems);
        }
        let t0 = std::time::Instant::now();
        let mut acc = 0u8;
        let mut i = 0;
        while i < bytes.len() {
            acc ^= bytes[i];
            i += 4096;
        }
        std::hint::black_box(acc);
        let read = t0.elapsed().as_nanos();
        let t1 = std::time::Instant::now();
        let out = dequant_blocks(ttype, bytes, n_elems);
        let deq = t1.elapsed().as_nanos();
        PROF_READ_NS.with(|c| c.set(c.get() + read));
        PROF_DEQ_NS.with(|c| c.set(c.get() + deq));
        PROF_BYTES.with(|c| c.set(c.get() + bytes.len() as u64));
        PROF_CALLS.with(|c| c.set(c.get() + 1));
        out
    }

    /// Dequantize a whole tensor by GGUF name to f32 (on demand; drop promptly).
    pub fn dequant_name(&self, name: &str) -> Result<Vec<f32>> {
        // ROUND 460: this is the ONE place a tensor's values are consumed, so it is
        // the only place a read must be recorded. See `read_names`.
        if let Ok(mut s) = self.read_names.lock() {
            s.insert(name.to_string());
        }
        let h = self
            .handle(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
        self.dequant_timed(h.ttype, self.bytes_for(h)?, h.n_elems() as usize)
            .with_context(|| format!("dequant {name} ({:?})", h.ttype))
    }

    /// Dequantize a single row of a 2-D tensor (e.g. embedding table [vocab, hidden]).
    pub fn dequant_row(&self, name: &str, row: usize, n_rows: usize) -> Result<Vec<f32>> {
        let h = self
            .handle(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
        let total = h.n_elems() as usize;
        if total % n_rows != 0 {
            bail!("{name}: n_elems {total} not divisible by n_rows {n_rows}");
        }
        let per_row = total / n_rows;
        let bs = h.ttype.block_size();
        let ts = h.ttype.type_size();
        if per_row % bs != 0 {
            bail!("{name}: per-row {per_row} not a multiple of block {bs}");
        }
        let bytes_per_row = (per_row / bs) * ts;
        let bytes = self.bytes_for(h)?;
        let start = row * bytes_per_row;
        let end = start + bytes_per_row;
        if end > bytes.len() {
            bail!("{name}: row {row} byte range out of bounds");
        }
        dequant_blocks(h.ttype, &bytes[start..end], per_row)
            .with_context(|| format!("dequant row {row} of {name} ({:?})", h.ttype))
    }

    /// Dequantize a single expert `e` of a 3-D expert tensor `[n_expert, …]`.
    pub fn dequant_expert(&self, name: &str, e: usize, n_expert: usize) -> Result<Vec<f32>> {
        let h = self
            .handle(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
        let total = h.n_elems() as usize;
        if total % n_expert != 0 {
            bail!("{name}: n_elems {total} not divisible by n_expert {n_expert}");
        }
        let per_expert = total / n_expert;
        let bs = h.ttype.block_size();
        let ts = h.ttype.type_size();
        if per_expert % bs != 0 {
            bail!("{name}: per-expert {per_expert} not a multiple of block {bs}");
        }
        let bytes_per_expert = (per_expert / bs) * ts;
        let bytes = self.bytes_for(h)?;
        let start = e * bytes_per_expert;
        let end = start + bytes_per_expert;
        if end > bytes.len() {
            bail!("{name}: expert {e} byte range out of bounds");
        }
        self.dequant_timed(h.ttype, &bytes[start..end], per_expert)
            .with_context(|| format!("dequant expert {e} of {name} ({:?})", h.ttype))
    }

    /// Thread-limited variant of `dequant_expert` for use inside parallel expert
    /// loops — each expert gets `max_threads` dequant threads so the total across
    /// all concurrent experts stays near the hardware parallelism.
    pub fn dequant_expert_par(
        &self, name: &str, e: usize, n_expert: usize, max_threads: usize,
    ) -> Result<Vec<f32>> {
        let h = self
            .handle(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
        let total = h.n_elems() as usize;
        if total % n_expert != 0 {
            bail!("{name}: n_elems {total} not divisible by n_expert {n_expert}");
        }
        let per_expert = total / n_expert;
        let bs = h.ttype.block_size();
        let ts = h.ttype.type_size();
        if per_expert % bs != 0 {
            bail!("{name}: per-expert {per_expert} not a multiple of block {bs}");
        }
        let bytes_per_expert = (per_expert / bs) * ts;
        let bytes = self.bytes_for(h)?;
        let start = e * bytes_per_expert;
        let end = start + bytes_per_expert;
        if end > bytes.len() {
            bail!("{name}: expert {e} byte range out of bounds");
        }
        dequant_blocks_with_threads(h.ttype, &bytes[start..end], per_expert, max_threads)
            .with_context(|| format!("dequant_par expert {e} of {name} ({:?})", h.ttype))
    }

    /// Raw (un-dequantized) mmap bytes + quant type + element count for a tensor —
    /// the no-copy feed for GPU inline-dequant matvec kernels (e.g. IQ1_S). The
    /// returned slice borrows the model mmap directly (no f32 materialization).
    pub fn raw_handle(&self, name: &str) -> Result<(&[u8], GgmlType, usize)> {
        let h = self
            .handle(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
        Ok((self.bytes_for(h)?, h.ttype, h.n_elems() as usize))
    }

    /// Raw bytes + quant type + per-expert element count for one expert `e` of a
    /// 3-D `[n_expert, …]` tensor (no dequant). Twin of `dequant_expert`.
    pub fn raw_expert(
        &self,
        name: &str,
        e: usize,
        n_expert: usize,
    ) -> Result<(&[u8], GgmlType, usize)> {
        let h = self
            .handle(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
        let total = h.n_elems() as usize;
        anyhow::ensure!(
            total % n_expert == 0,
            "{name}: n_elems {total} not /{n_expert}"
        );
        let per_expert = total / n_expert;
        let bs = h.ttype.block_size();
        let ts = h.ttype.type_size();
        anyhow::ensure!(
            per_expert % bs == 0,
            "{name}: per-expert {per_expert} not /block {bs}"
        );
        let bytes_per_expert = (per_expert / bs) * ts;
        let bytes = self.bytes_for(h)?;
        let start = e * bytes_per_expert;
        let end = start + bytes_per_expert;
        anyhow::ensure!(end <= bytes.len(), "{name}: expert {e} byte range OOB");
        Ok((&bytes[start..end], h.ttype, per_expert))
    }

    /// Issue madvise(WILLNEED) on the byte ranges for the given experts within
    /// a tensor, triggering kernel read-ahead before the compute threads touch
    /// the data. No-op on non-Linux.
    #[cfg(target_os = "linux")]
    pub fn prefetch_experts(&self, name: &str, experts: &[usize], n_expert: usize) {
        let Some(h) = self.handle(name) else { return };
        let total = h.n_elems() as usize;
        if total % n_expert != 0 { return; }
        let per_expert = total / n_expert;
        let bs = h.ttype.block_size();
        let ts = h.ttype.type_size();
        if per_expert % bs != 0 { return; }
        let bytes_per_expert = (per_expert / bs) * ts;
        let Ok(bytes) = self.bytes_for(h) else { return };
        for &e in experts {
            let start = e * bytes_per_expert;
            let end = (start + bytes_per_expert).min(bytes.len());
            if start >= bytes.len() { continue; }
            let ptr = bytes[start..end].as_ptr();
            let len = end - start;
            // Page-align for madvise.
            let page = 4096usize;
            let aligned = (ptr as usize) & !(page - 1);
            let total_len = len + (ptr as usize - aligned);
            unsafe {
                libc::madvise(aligned as *mut libc::c_void, total_len, libc::MADV_WILLNEED);
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn prefetch_experts(&self, _name: &str, _experts: &[usize], _n_expert: usize) {}

    /// Issue madvise(WILLNEED) on a WHOLE tensor's bytes, so the kernel starts reading it
    /// before the compute reaches it. Round 347: the first prefill token spent 8.5 s faulting
    /// in 6.4 GB of Q8_0 attention planes one layer at a time; the syscall is cheap and the
    /// kernel does the readahead asynchronously. No-op on non-Linux.
    #[cfg(target_os = "linux")]
    pub fn prefetch_tensor(&self, name: &str) {
        let Some(h) = self.handle(name) else { return };
        let Ok(bytes) = self.bytes_for(h) else { return };
        if bytes.is_empty() { return; }
        let ptr = bytes.as_ptr();
        let len = bytes.len();
        let page = 4096usize;
        let aligned = (ptr as usize) & !(page - 1);
        let total = len + (ptr as usize - aligned);
        unsafe {
            libc::madvise(aligned as *mut libc::c_void, total, libc::MADV_WILLNEED);
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn prefetch_tensor(&self, _name: &str) {}

    /// The FULL shard mmap slice containing tensor `name`, plus the tensor's byte
    /// offset within it. Lets a caller wrap the WHOLE shard as ONE no-copy GPU buffer
    /// (registered once) and index tensors/experts by offset — so the GPU lazy-faults
    /// only the touched expert pages instead of forcing a per-tensor buffer resident.
    pub fn shard_and_offset(&self, name: &str) -> Result<(&[u8], usize)> {
        let h = self
            .handle(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))?;
        Ok((self.shards[h.shard].mmap.as_slice(), h.abs_offset as usize))
    }
}

/// Public entry point so `gguf::validate_ds4_layout` can load multi-shard
/// MXFP4 files whose tensors live in later shards.
pub fn discover_shards_pub(first: &Path) -> Result<Vec<PathBuf>> {
    discover_shards(first)
}

/// `…-<idx>-of-<count>.gguf` → all `count` ordered shard paths. A non-split
/// name returns the single path.
fn discover_shards(first: &Path) -> Result<Vec<PathBuf>> {
    let name = first
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| anyhow!("bad shard path"))?;
    let Some(of_pos) = name.find("-of-") else {
        return Ok(vec![first.to_path_buf()]);
    };
    let after = &name[of_pos + 4..];
    let count_str: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
    let Ok(count) = count_str.parse::<usize>() else {
        return Ok(vec![first.to_path_buf()]);
    };
    let before = &name[..of_pos];
    let dash = before
        .rfind('-')
        .ok_or_else(|| anyhow!("shard name missing index field: {name}"))?;
    let prefix = &before[..dash];
    let width = count_str.len();
    let dir = first.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::with_capacity(count);
    for i in 1..=count {
        let p = dir.join(format!("{prefix}-{i:0width$}-of-{count_str}.gguf"));
        if !p.exists() {
            bail!("missing shard {} (split.count={count})", p.display());
        }
        out.push(p);
    }
    Ok(out)
}

// ============================ dequantization ===============================
// Reference ggml/antirez block layouts. Covers the Unsloth UD-IQ1_S "dynamic"
// quant mix (most tensors IQ1_S; embeddings/output/attention promoted to
// Q4_K/Q5_K/Q6_K/IQ2_XXS, biases F32). IQ1_S/IQ1_M/IQ2_XXS use the exact ggml
// grid tables (glm5_iq_grids.rs, extracted verbatim from ggml-common.h).

/// Dequantize to f32, parallelizing large block-quant tensors across all cores.
/// Each GGUF block (`block_size` elems in `type_size` bytes) is independent, so
/// we split block-aligned byte ranges over `std::thread::scope` and concatenate.
/// Small tensors / non-block layouts fall through to the serial path. This is the
/// decode-step lever-1 win: the per-token dequant (44% of the step, ~27s) ran on
/// ONE core — IQ1_S→f32 is CPU-heavy and embarrassingly parallel.
/// ROUND 524: `dequant_blocks` with an EXPLICIT thread count, so a measurement can match the
/// decode's width. The fallback expert path passes `thr_per = (cores/8).max(1)` = 2 on this box,
/// while `dequant_blocks` below passes `available_parallelism()` = 20 -- a ten-fold difference
/// that round 522's microbenchmark inherited without noticing, which is why it found removing
/// dequantisation free while round 523 measured it at 95-99% of the decode's expert wall.
pub fn dequant_blocks_n(
    ttype: GgmlType,
    bytes: &[u8],
    n_elems: usize,
    threads: usize,
) -> Result<Vec<f32>> {
    dequant_blocks_with_threads(ttype, bytes, n_elems, threads)
}

pub fn dequant_blocks(ttype: GgmlType, bytes: &[u8], n_elems: usize) -> Result<Vec<f32>> {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    dequant_blocks_with_threads(ttype, bytes, n_elems, threads)
}

/// Thread-limited dequant: uses at most `max_threads` worker threads.
/// Called from parallel expert loops with `cores / n_experts` to avoid
/// oversubscription while still benefiting from intra-expert parallelism.
fn dequant_blocks_with_threads(
    ttype: GgmlType, bytes: &[u8], n_elems: usize, max_threads: usize,
) -> Result<Vec<f32>> {
    let bs = ttype.block_size();
    let ts = ttype.type_size();
    let threads = max_threads;
    // Only parallelize when it pays: known block layout, exact byte count, big
    // enough to amortize ~N thread spawns (bs*1024 elems ≈ a non-trivial tensor).
    if bs == 0
        || ts == 0
        || threads <= 1
        || n_elems % bs != 0
        || bytes.len() != (n_elems / bs) * ts
        || n_elems < bs * 1024
    {
        return dequant_blocks_serial(ttype, bytes, n_elems);
    }
    let n_blocks = n_elems / bs;
    let chunk_blocks = n_blocks.div_ceil(threads);
    let parts: Result<Vec<Vec<f32>>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        let mut b = 0usize;
        while b < n_blocks {
            let nb = chunk_blocks.min(n_blocks - b);
            let sub = &bytes[b * ts..(b + nb) * ts];
            let sub_n = nb * bs;
            handles.push(s.spawn(move || dequant_blocks_serial(ttype, sub, sub_n)));
            b += nb;
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("dequant worker panicked"))
            .collect()
    });
    let parts = parts?;
    let mut out = Vec::with_capacity(n_elems);
    for p in &parts {
        out.extend_from_slice(p);
    }
    Ok(out)
}

/// MX FP4 (E2M1) — ggml type 39, 32 values per 17-byte block.
///
/// Faithful port of antirez's `ds4_vec_dot_mxfp4_f32` layout (ds4.c @1f862bd).
/// Two details are NOT guessable and are the whole reason this was read rather
/// than inferred:
///
/// 1. **Nibble order is split, not interleaved.** The low nibble of byte `j`
///    holds element `j`; the high nibble holds element `j + 16`. Reading them
///    as consecutive pairs decodes every block into noise.
/// 2. **e8m0 has a zero special case.** `e == 0` means 2^-127, encoded as bits
///    `0x0040_0000` — not 2^(0-127), which would be a denormal.
/// The 16 FP4 (E2M1) code points, sign-magnitude ordered.
const MXFP4_VALUES: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

pub fn dequant_mxfp4(bytes: &[u8]) -> Vec<f32> {
    const QK: usize = 32;
    const BLK: usize = 17;
    let nb = bytes.len() / BLK;
    let mut out = vec![0f32; nb * QK];
    for ib in 0..nb {
        let blk = &bytes[ib * BLK..(ib + 1) * BLK];
        let d = e8m0_to_f32(blk[0]);
        let qs = &blk[1..BLK];
        let base = ib * QK;
        for (j, &q) in qs.iter().enumerate() {
            out[base + j] = d * MXFP4_VALUES[(q & 0x0f) as usize];
            out[base + j + QK / 2] = d * MXFP4_VALUES[(q >> 4) as usize];
        }
    }
    out
}

/// e8m0 shared micro-exponent → f32. `e == 0` is 2^-127 (not a denormal),
/// `e == 255` is NaN per the OCP MX spec — mapped to 0.0 so the block's
/// dequantized values are all zero (safe for downstream quantisation).
#[inline]
pub fn e8m0_to_f32(e: u8) -> f32 {
    f32::from_bits(match e {
        0 => 0x0040_0000,   // 2^-127
        255 => 0,           // NaN → 0.0: zeroes out the whole block
        _ => (e as u32) << 23,
    })
}

fn dequant_blocks_serial(ttype: GgmlType, bytes: &[u8], n_elems: usize) -> Result<Vec<f32>> {
    let out = match ttype {
        GgmlType::F32 => bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        GgmlType::F16 => bytes
            .chunks_exact(2)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        GgmlType::BF16 => bytes
            .chunks_exact(2)
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect(),
        GgmlType::Q8_0 => dequant_q8_0(bytes),
        GgmlType::MXFP4 => dequant_mxfp4(bytes),
        GgmlType::Q4_0 => dequant_q4_0(bytes),
        GgmlType::Q4_K => dequant_q4_k(bytes),
        GgmlType::Q5_K => dequant_q5_k(bytes),
        GgmlType::Q6_K => dequant_q6_k(bytes),
        GgmlType::Q2_K => dequant_q2_k(bytes),
        GgmlType::Q3_K => dequant_q3_k(bytes),
        GgmlType::IQ2_XXS => dequant_iq2_xxs(bytes),
        GgmlType::IQ3_XXS => dequant_iq3_xxs(bytes),
        GgmlType::IQ4_NL => dequant_iq4_nl(bytes),
        GgmlType::IQ4_XS => dequant_iq4_xs(bytes),
        GgmlType::IQ1_S => dequant_iq1_s(bytes),
        GgmlType::IQ1_M => dequant_iq1_m(bytes),
        other => bail!("dequant_blocks: unsupported type {:?}", other),
    };
    if out.len() != n_elems {
        bail!(
            "dequant_blocks {:?}: produced {} elems, expected {}",
            ttype,
            out.len(),
            n_elems
        );
    }
    Ok(out)
}

/// [`dequant_blocks_serial`] writing into a caller-owned buffer.
///
/// Only IQ1_S has an into-slice decoder, because it is the only type on V4.1's
/// hot path -- every expert projection is IQ1_S, and this site decodes 22.65 G
/// elements per token through it. Every other type decodes into a fresh Vec and
/// is copied, which is no worse than before for the types that reach it.
fn dequant_blocks_into(ttype: GgmlType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    match ttype {
        GgmlType::IQ1_S => {
            let have = bytes.len() / 50 * 256;
            if have != out.len() {
                bail!(
                    "dequant_blocks_into IQ1_S: {} bytes decode to {} elems, buffer holds {}",
                    bytes.len(),
                    have,
                    out.len()
                );
            }
            dequant_iq1_s_into(bytes, out);
            Ok(())
        }
        other => {
            let v = dequant_blocks_serial(other, bytes, out.len())?;
            out.copy_from_slice(&v);
            Ok(())
        }
    }
}

/// `y[o] = Σ_k W[o,k]·x[k]` read STRAIGHT from the quantised bytes.
///
/// `W` is row-major `[d_out, x.len()]` in `ttype`'s block layout. Each output
/// row's blocks are decoded into a small per-row buffer and consumed there, so
/// the whole f32 plane — ~47 MB for one 2304x5120 expert projection — is never
/// materialised. That is the point: the materialising route makes four passes
/// over those 47 MB (the decode writes it, the concat copies it, the caller
/// stacks it, the matvec reads it) where this one reads 2.4 MB of quantised
/// bytes once. Measured on the host, a 3-token V4.1 run spent 206 s of 361 s
/// decoding and stacking expert planes against 14 s in the matvecs over them.
///
/// BIT-IDENTICAL to `matvec_f32(&dequant_blocks(ttype, bytes, d_out * d_in)?, x, d_out)`:
/// the same decoder produces each row, and each row's dot is the same reduction
/// in the same k order, under either setting of `DS4_MATVEC_F32_FIDELITY`.
///
/// Falls back to the materialising route when a row has no byte range of its
/// own — a type with no block layout, or `x.len()` not a whole number of blocks.
pub fn matvec_quant_rows(
    ttype: GgmlType,
    bytes: &[u8],
    x: &[f32],
    d_out: usize,
) -> Result<Vec<f32>> {
    let d_in = x.len();
    let (bs, ts) = (ttype.block_size(), ttype.type_size());
    if bs == 0 || ts == 0 || d_in == 0 || d_in % bs != 0 {
        let w = dequant_blocks(ttype, bytes, d_out * d_in)?;
        return Ok(crate::forward::matvec_f32(&w, x, d_out));
    }
    let row_bytes = d_in / bs * ts;
    if bytes.len() != d_out * row_bytes {
        bail!(
            "matvec_quant_rows {:?}: {} bytes is not {} rows of {} elems ({} B per row)",
            ttype,
            bytes.len(),
            d_out,
            d_in,
            row_bytes
        );
    }
    let antirez_fidelity = std::env::var("DS4_MATVEC_F32_FIDELITY").ok().as_deref() == Some("1");
    // The two reductions `matvec_f32` offers, so this path switches with it
    // rather than pinning one of them.
    let row_dot = |row: &[f32]| -> f32 {
        if antirez_fidelity {
            crate::forward::dot_f32_antirez(row, x)
        } else {
            row.iter()
                .zip(x.iter())
                .map(|(&wv, &xv)| wv as f64 * xv as f64)
                .sum::<f64>() as f32
        }
    };
    let row_dot = &row_dot;
    // One job per 8 output rows, capped by the pool's width. Rows are
    // independent and each job writes its own disjoint range of the output, so
    // the split cannot change the result -- held by
    // `matvec_quant_rows_is_bit_identical_to_dequant_then_matvec`.
    //
    // The jobs run on the PERSISTENT pool, not on a fresh thread::scope per call:
    // round 245 measured a scoped spawn+join at 54.9 us on the 910b host, serial on
    // the caller's thread, and this site plus matvec_f32 created 119872 of them per
    // token -- 6.58 s of a 9.1 s decode step.
    // 8 rows per job, for the reason given in forward::matvec_f32: the 64 was an
    // amortisation of thread creation, which the pool already paid once.
    let n_jobs = crate::pool::width().min(d_out.div_ceil(8)).max(1);
    // Round 244 split: with DS4_TIME_OPS=1 this reports how much of the streamed
    // matvec is the per-row DEQUANTISATION and how much is the dot. The reduction
    // arm (DS4_MATVEC_F32_FIDELITY, 8 f32 FMA lanes instead of an f64 scalar fold)
    // moved the whole step by only 8%, so the remaining cost has to be attributed
    // rather than guessed. Cost of the instrument: two Instant::now() per row
    // against about 10 us of row work, and one aggregator lock per job.
    let timing = crate::op_timer::enabled();
    // Writes one output slot per row of `sub`, in order, so a job's slice of the
    // output is exactly the rows its byte range covers.
    // IQ1_S under the default reduction skips the f32 plane entirely: the fused
    // dot is bit-identical to decode-then-dot (the argument is on dot_iq1s_f64),
    // so dispatching here is a pure traffic change and the bit-identity test
    // covers it unchanged. The fidelity arm keeps the materialising route.
    // DS4_IQ1S_FUSED=0 forces the materialising route back on for IQ1_S. It is
    // a PAIRED CONTROL, not a feature flag: this host is shared with another
    // tenant whose load drifts by more than the effect being measured -- between
    // two runs ten minutes apart, ops this change does not touch moved 9-20%
    // (qkv_b_batched 2194 -> 2534 ms, router_logits_batched 1268 -> 1521) -- so
    // the two routes have to be timed ALTERNATELY in one window instead of in
    // two rounds.
    let fused_iq1s = ttype == GgmlType::IQ1_S
        && !antirez_fidelity
        && std::env::var("DS4_IQ1S_FUSED").ok().as_deref() != Some("0");
    // IQ2_XXS takes the same treatment, for the same reason and with the same paired
    // control. The gate was IQ1_S-only, and the pinned build stores a third of its expert
    // tensors as IQ2_XXS, so those rows were the 26.36% of the timed decode that still
    // paid a separate dequantisation (round 273: 560.2 us dequant + 217.1 us dot per job
    // against 655.6 us fused). DS4_IQ2XXS_FUSED=0 forces the materialising route back, so
    // the two can be timed ALTERNATELY in one window -- this host's other tenant drifts by
    // more than the effect, which is why round 249 made the IQ1_S flag a control rather
    // than a feature switch.
    let fused_iq2xxs = ttype == GgmlType::IQ2_XXS
        && !antirez_fidelity
        && std::env::var("DS4_IQ2XXS_FUSED").ok().as_deref() != Some("0");
    // MXFP4 takes the same treatment, and it is the type every DS4-Flash expert projection is
    // stored in. It had NO into-slice decoder, so `dequant_blocks_into` materialised each row
    // through `dequant_mxfp4`'s fresh Vec and copied it back -- one allocation and two passes over
    // 4096 f32 per row, for ~297k jobs of 8 rows per token. `DS4_MXFP4_FUSED=0` keeps the
    // materialising route available as the paired control the two flags above exist for.
    let fused_mxfp4 = ttype == GgmlType::MXFP4
        && !antirez_fidelity
        && std::env::var("DS4_MXFP4_FUSED").ok().as_deref() != Some("0");
    // NEON decode+dot for MXFP4, opt-in while it is measured. It is NOT bit-identical to the
    // decode-then-dot arm (f32 accumulation, different order), so it cannot be the default without
    // moving the oracle taps; the paired control is DS4_MXFP4_NEON=0 vs 1 on the same host.
    // On a non-aarch64 host the flag still parses, and the helper falls back to the f64 dot.
    let use_neon = ttype == GgmlType::MXFP4
        && !antirez_fidelity
        && std::env::var("DS4_MXFP4_NEON").ok().as_deref() == Some("1");
    let decode_rows = |sub: &[u8], slots: &mut [f32]| -> Result<()> {
        if fused_iq1s || fused_iq2xxs || fused_mxfp4 || use_neon {
            let mut ns = 0u128;
            for (r, slot) in slots.iter_mut().enumerate() {
                let t0 = std::time::Instant::now();
                let row = &sub[r * row_bytes..(r + 1) * row_bytes];
                *slot = if fused_iq1s {
                    dot_iq1s_f64(row, x)
                } else if fused_iq2xxs {
                    dot_iq2xxs_f64(row, x)
                } else if use_neon {
                    dot_mxfp4_neon_or_f64(row, x)
                } else {
                    dot_mxfp4_f64(row, x)
                };
                if timing {
                    ns += t0.elapsed().as_nanos();
                }
            }
            if timing {
                // Replaces the quant_row_dequant / quant_row_dot pair for this
                // type: there is no separate decode step left to time, so a
                // cross-round comparison is decode+dot against this one row.
                crate::op_timer::record("quant_row_fused_dot", ns);
            }
            return Ok(());
        }
        let mut dq_ns = 0u128;
        let mut dot_ns = 0u128;
        // ONE row buffer per JOB, reused for every row the job owns. The old form
        // allocated a d_in-element Vec per row and dropped it: 20 KiB at d_in
        // 5120, 6.2 M of them per token. Round 247 measured the summed per-row
        // decode wall tracking the worker count rather than the work, which named
        // the per-row buffer as the shared resource without saying which part of
        // it cost -- the arena or the write form. This removes the arena half.
        let mut row = vec![0.0f32; d_in];
        for (r, slot) in slots.iter_mut().enumerate() {
            let t0 = std::time::Instant::now();
            dequant_blocks_into(ttype, &sub[r * row_bytes..(r + 1) * row_bytes], &mut row)?;
            let t1 = std::time::Instant::now();
            *slot = row_dot(&row);
            if timing {
                let t2 = std::time::Instant::now();
                dq_ns += t1.duration_since(t0).as_nanos();
                dot_ns += t2.duration_since(t1).as_nanos();
            }
        }
        if timing {
            crate::op_timer::record("quant_row_dequant", dq_ns);
            crate::op_timer::record("quant_row_dot", dot_ns);
        }
        Ok(())
    };
    let mut out = vec![0.0f32; d_out];
    if n_jobs <= 1 {
        decode_rows(bytes, &mut out)?;
        return Ok(out);
    }
    let chunk = d_out.div_ceil(n_jobs);
    // The first error any job hits; the rest of the batch still runs, which costs
    // one wasted call and keeps the pool protocol simple (a job cannot abort a
    // batch). A decode error here is a wrong tensor type or a truncated shard, so
    // it is not a hot path.
    let first_err: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
    {
        let decode_rows = &decode_rows;
        let view = crate::pool::DisjointMut::new(out.as_mut_slice());
        crate::pool::par_for(n_jobs, &|c| {
            let start = c * chunk;
            if start >= d_out {
                return;
            }
            let end = (start + chunk).min(d_out);
            // SAFETY: job c owns rows [start, end) and distinct c give
            // non-overlapping ranges, because every job uses the same chunk.
            let slots = unsafe { view.range(start, end) };
            let sub = &bytes[start * row_bytes..end * row_bytes];
            if let Err(e) = decode_rows(sub, slots) {
                let mut g = first_err.lock().unwrap_or_else(|p| p.into_inner());
                if g.is_none() {
                    *g = Some(e);
                }
            }
        });
    }
    if let Some(e) = first_err.into_inner().unwrap_or_else(|p| p.into_inner()) {
        return Err(e);
    }
    Ok(out)
}

/// Rows `[start, end)` of a quantised plane into `out[0..end-start]`, for a caller that has
/// already submitted the parallel batch itself.
///
/// A chunk is a slice of the plane, so this reuses [`matvec_quant_rows`] exactly -- including its
/// fused-vs-materialising dispatch -- and cannot drift from it. `matvec_quant_rows`'s own pool
/// submission runs inline when called from a pool job (the pool forbids nested batches), which is
/// what makes this safe inside one outer `par_for`.
pub fn matvec_quant_rows_chunk(
    ttype: GgmlType,
    bytes: &[u8],
    x: &[f32],
    rows_total: usize,
    start: usize,
    end: usize,
    out: &mut [f32],
) -> Result<()> {
    anyhow::ensure!(start < end && end <= rows_total, "rows {start}..{end} of {rows_total}");
    anyhow::ensure!(
        out.len() == end - start,
        "chunk out is {} rows, wanted {}",
        out.len(),
        end - start
    );
    let d_in = x.len();
    let (bs, ts) = (ttype.block_size(), ttype.type_size());
    if bs == 0 || ts == 0 || d_in == 0 || d_in % bs != 0 {
        let all = matvec_quant_rows(ttype, bytes, x, rows_total)?;
        out.copy_from_slice(&all[start..end]);
        return Ok(());
    }
    let row_bytes = d_in / bs * ts;
    anyhow::ensure!(
        bytes.len() == rows_total * row_bytes,
        "plane is {} bytes, expected {}",
        bytes.len(),
        rows_total * row_bytes
    );
    let vals = matvec_quant_rows(ttype, &bytes[start * row_bytes..end * row_bytes], x, end - start)?;
    out.copy_from_slice(&vals);
    Ok(())
}

/// Can [`dequant_blocks`] read this type?
///
/// DERIVED, not a second list: the match in `dequant_blocks_serial` is the
/// authority, and an empty tensor either decodes to nothing or is refused. A
/// hand-maintained "supported types" table beside that match would be a copy
/// that can disagree with it — which is how a caller ends up accepting a type
/// the dequantiser then rejects at the first real block.
pub fn dequantizable(ttype: GgmlType) -> bool {
    dequant_blocks_serial(ttype, &[], 0).is_ok()
}

fn dequant_q8_0(bytes: &[u8]) -> Vec<f32> {
    let nb = bytes.len() / 34;
    let mut out = Vec::with_capacity(nb * 32);
    for ib in 0..nb {
        let blk = &bytes[ib * 34..ib * 34 + 34];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for k in 0..32 {
            out.push(d * (blk[2 + k] as i8) as f32);
        }
    }
    out
}

fn dequant_q4_0(bytes: &[u8]) -> Vec<f32> {
    let nb = bytes.len() / 18;
    let mut out = vec![0.0f32; nb * 32];
    for ib in 0..nb {
        let blk = &bytes[ib * 18..ib * 18 + 18];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let base = ib * 32;
        for k in 0..16 {
            out[base + k] = d * ((qs[k] & 0x0F) as i32 - 8) as f32;
            out[base + 16 + k] = d * ((qs[k] >> 4) as i32 - 8) as f32;
        }
    }
    out
}

// ---- k-quants (super-block of 256) ----

/// `block_q2_K` (84 B, 256 w): scales[16] qs[64] d(half) dmin(half). Sixteen
/// 6-bit-packed scale/min pairs, 2-bit quants, `dl*q - ml` per weight.
///
/// Public because it is the serving path's entry point for GLM-5.3's expert
/// tensors, not only this module's streaming reader: `engine_ascend`'s expert
/// provider dispatches on the GGUF type and calls it through `dequant_blocks`.
pub fn dequant_q2_k(bytes: &[u8]) -> Vec<f32> {
    let nb = bytes.len() / 84;
    let mut out = Vec::with_capacity(nb * 256);
    for ib in 0..nb {
        let blk = &bytes[ib * 84..ib * 84 + 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        for i_sb in 0..16u32 {
            let sc = scales[i_sb as usize];
            let dl = d * (sc & 0x0F) as f32;
            let ml = dmin * (sc >> 4) as f32;
            let q_off = ((i_sb / 8) * 32 + (i_sb & 1) * 16) as usize;
            let bf = ((i_sb / 2) & 3) as u8;
            let mask: u8 = 0x03u8 << (bf * 2);
            let shift = bf * 2;
            for k in 0..16 {
                let v = ((qs[q_off + k] & mask) >> shift) as f32;
                out.push(dl * v - ml);
            }
        }
    }
    out
}

/// `block_q3_K` (110 B, 256 w): hmask[32] qs[64] scales[12] d(half). Per ggml
/// dequantize_row_q3_K: 6-bit signed scales (centered 32), 2-bit qs + 1 high bit.
fn dequant_q3_k(bytes: &[u8]) -> Vec<f32> {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let nb = bytes.len() / 110;
    let mut out = vec![0.0f32; nb * 256];
    for ib in 0..nb {
        let blk = &bytes[ib * 110..ib * 110 + 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales_raw = &blk[96..108];
        let d_all = f16_bits_to_f32(u16::from_le_bytes([blk[108], blk[109]]));
        // unpack 16 6-bit scales, centered at 32 (ggml bit-twiddle).
        let mut aux = [0u32; 4];
        for i in 0..3 {
            aux[i] = u32::from_le_bytes([
                scales_raw[i * 4],
                scales_raw[i * 4 + 1],
                scales_raw[i * 4 + 2],
                scales_raw[i * 4 + 3],
            ]);
        }
        let tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
        aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
        aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
        aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
        let sbytes: Vec<u8> = aux.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut sc = [0i8; 16];
        for i in 0..16 {
            sc[i] = sbytes[i] as i8 - 32;
        }
        let base = ib * 256;
        let mut m: u8 = 1;
        let mut isc = 0usize;
        for n in (0..256usize).step_by(128) {
            let mut shift = 0u8;
            for _j in 0..4 {
                let dl = d_all * sc[isc] as f32;
                isc += 1;
                for l in 0..32usize {
                    let qi = (n / 128) * 32 + l;
                    let low = ((qs[qi] >> shift) & 3) as i32;
                    let high = if (hmask[l] & m) != 0 { 0 } else { 4 };
                    out[base + n + (shift as usize / 2) * 32 + l] = dl * (low - high) as f32;
                }
                shift += 2;
            }
            m <<= 1;
        }
    }
    out
}

fn dequant_q4_k(bytes: &[u8]) -> Vec<f32> {
    let nb = bytes.len() / 144;
    let mut out = vec![0.0f32; nb * 256];
    for ib in 0..nb {
        let blk = &bytes[ib * 144..ib * 144 + 144];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let base = ib * 256;
        let mut acc = 0usize;
        for i_sb in 0..8usize {
            let (sc, mn) = q4k_get_scale_min(scales, i_sb);
            let dl = d * sc as f32;
            let ml = dmin * mn as f32;
            let q = &qs[(i_sb / 2) * 32..(i_sb / 2) * 32 + 32];
            let hi = i_sb & 1;
            for k in 0..32 {
                let nib = if hi == 0 { q[k] & 0x0F } else { q[k] >> 4 };
                out[base + acc] = dl * nib as f32 - ml;
                acc += 1;
            }
        }
    }
    out
}

#[inline]
fn q4k_get_scale_min(scales: &[u8], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc, mn)
    }
}

fn dequant_q5_k(bytes: &[u8]) -> Vec<f32> {
    // block_q5_K: d(half) dmin(half) scales[12] qh[32] qs[128] = 176 B.
    let nb = bytes.len() / 176;
    let mut out = vec![0.0f32; nb * 256];
    for ib in 0..nb {
        let blk = &bytes[ib * 176..ib * 176 + 176];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let base = ib * 256;
        let mut acc = 0usize;
        for i_sb in 0..8usize {
            let (sc, mn) = q4k_get_scale_min(scales, i_sb);
            let dl = d * sc as f32;
            let ml = dmin * mn as f32;
            let q = &qs[(i_sb / 2) * 32..(i_sb / 2) * 32 + 32];
            let hi = i_sb & 1;
            let hbit = i_sb;
            for k in 0..32 {
                let nib = if hi == 0 { q[k] & 0x0F } else { q[k] >> 4 } as i32;
                let h = ((qh[k] >> hbit) & 1) as i32;
                out[base + acc] = dl * (nib + (h << 4)) as f32 - ml;
                acc += 1;
            }
        }
    }
    out
}

fn dequant_q6_k(bytes: &[u8]) -> Vec<f32> {
    // block_q6_K: ql[128] qh[64] scales[16](i8) d(half) = 210 B.
    let nb = bytes.len() / 210;
    let mut out = vec![0.0f32; nb * 256];
    for ib in 0..nb {
        let blk = &bytes[ib * 210..ib * 210 + 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let base = ib * 256;
        for n in (0..256usize).step_by(128) {
            let ql_h = &ql[(n / 2)..(n / 2) + 64];
            let qh_h = &qh[(n / 4)..(n / 4) + 32];
            let sc = &scales[(n / 16)..(n / 16) + 8];
            for l in 0..32usize {
                let is = l / 16;
                let q1 = ((ql_h[l] & 0x0F) as i32) | ((((qh_h[l]) & 3) as i32) << 4);
                let q2 = ((ql_h[l + 32] & 0x0F) as i32) | ((((qh_h[l] >> 2) & 3) as i32) << 4);
                let q3 = ((ql_h[l] >> 4) as i32) | ((((qh_h[l] >> 4) & 3) as i32) << 4);
                let q4 = ((ql_h[l + 32] >> 4) as i32) | ((((qh_h[l] >> 6) & 3) as i32) << 4);
                out[base + n + l] = d * (sc[is] as i8) as f32 * (q1 - 32) as f32;
                out[base + n + l + 32] = d * (sc[is + 2] as i8) as f32 * (q2 - 32) as f32;
                out[base + n + l + 64] = d * (sc[is + 4] as i8) as f32 * (q3 - 32) as f32;
                out[base + n + l + 96] = d * (sc[is + 6] as i8) as f32 * (q4 - 32) as f32;
            }
        }
    }
    out
}

// ---- i-quants (exact ggml reference; grids in glm5_iq_grids.rs) ----

fn dequant_iq2_xxs(bytes: &[u8]) -> Vec<f32> {
    let grid = iq2xxs_grid_tbl();
    let ksigns = &KSIGNS_IQ2XS_RAW;
    let nb = bytes.len() / 66;
    let mut out = Vec::with_capacity(nb * 256);
    for ib in 0..nb {
        let blk = &bytes[ib * 66..ib * 66 + 66];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut qs = [0u16; 32];
        for i in 0..32 {
            qs[i] = u16::from_le_bytes([blk[2 + 2 * i], blk[2 + 2 * i + 1]]);
        }
        for ib32 in 0..8u32 {
            let q2 = &qs[(4 * ib32) as usize..(4 * ib32 + 4) as usize];
            let aux32_g = (q2[0] as u32) | ((q2[1] as u32) << 16);
            let aux32_s = (q2[2] as u32) | ((q2[3] as u32) << 16);
            let aux8 = aux32_g.to_le_bytes();
            let dl = d * (0.5 + (aux32_s >> 28) as f32) * 0.25;
            for k in 0..4u32 {
                let grid_bytes = grid[aux8[k as usize] as usize].to_le_bytes();
                let signs = ksigns[((aux32_s >> (7 * k)) & 127) as usize];
                for i in 0..8 {
                    let s = if (signs & (1u8 << i)) != 0 { -1.0 } else { 1.0 };
                    out.push(dl * (grid_bytes[i] as i8) as f32 * s);
                }
            }
        }
    }
    out
}

/// `block_iq3_xxs` (98 B, 256 w): d(half,0..2) qs[64](2..66) scales_and_signs[32]
/// (66..98). Per ggml dequantize_row_iq3_xxs: 8 ib32; aux32 = scales_and_signs
/// word; db = d*(0.5+(aux32>>28))*0.5; 4 sub-l each 2 grid bytes (u32→4 u8) with
/// ksigns_iq2xs sign mask. iq3xxs_grid is u32 (4 packed u8 lattice points).
fn dequant_iq3_xxs(bytes: &[u8]) -> Vec<f32> {
    let grid = iq3xxs_grid_tbl();
    let ksigns = &KSIGNS_IQ2XS_RAW;
    let kmask = &KMASK_IQ2XS_RAW;
    let nb = bytes.len() / 98;
    let mut out = Vec::with_capacity(nb * 256);
    for i in 0..nb {
        let blk = &bytes[i * 98..i * 98 + 98];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66]; // 64 bytes
        let sas = &blk[66..98]; // scales_and_signs, 32 bytes
        for ib32 in 0..8usize {
            let aux32 = u32::from_le_bytes([
                sas[4 * ib32],
                sas[4 * ib32 + 1],
                sas[4 * ib32 + 2],
                sas[4 * ib32 + 3],
            ]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            for l in 0..4usize {
                let signs = ksigns[((aux32 >> (7 * l)) & 127) as usize];
                let g1 = grid[qs[8 * ib32 + 2 * l] as usize].to_le_bytes();
                let g2 = grid[qs[8 * ib32 + 2 * l + 1] as usize].to_le_bytes();
                // ggml writes y[j+0] (g1) and y[j+4] (g2); sequential push order
                // is y[0..4] from g1 then y[4..8] from g2.
                for j in 0..4usize {
                    let s1 = if signs & kmask[j] != 0 { -1.0 } else { 1.0 };
                    out.push(db * g1[j] as f32 * s1);
                }
                for j in 0..4usize {
                    let s2 = if signs & kmask[j + 4] != 0 { -1.0 } else { 1.0 };
                    out.push(db * g2[j] as f32 * s2);
                }
            }
        }
    }
    out
}

/// `block_iq4_nl` (18 B, 32 w): d(half, 0..2) qs[16](2..18). Per ggml
/// dequantize_row_iq4_nl: the low nibble of `qs[j]` indexes value `j` and the
/// high nibble value `j + 16`, both through the same non-linear `kvalues_iq4nl`
/// table IQ4_XS uses, scaled by the one block scale (no sub-block scales).
///
/// Public because V4.1 Flash's combined n-gram table (`per_layer_token_embd`)
/// is IQ4_NL, and `engram::decode_engram_row_iq4nl` decodes its rows through
/// this one copy of the table rather than a second transcription of it.
pub fn dequant_iq4_nl(bytes: &[u8]) -> Vec<f32> {
    let kv = &KVALUES_IQ4NL_RAW;
    let nb = bytes.len() / 18;
    let mut out = vec![0.0f32; nb * 32];
    for i in 0..nb {
        let blk = &bytes[i * 18..i * 18 + 18];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let base = i * 32;
        for j in 0..16usize {
            out[base + j] = d * kv[(qs[j] & 0xf) as usize] as f32;
            out[base + 16 + j] = d * kv[(qs[j] >> 4) as usize] as f32;
        }
    }
    out
}

/// `block_iq4_xs` (136 B, 256 w): d(half,0..2) scales_h u16(2..4) scales_l[4]
/// (4..8) qs[128](8..136). Per ggml dequantize_row_iq4_xs: 8 ib; ls 6-bit from
/// scales_l nibble + scales_h 2-bit; dl = d*(ls-32); nibbles → kvalues_iq4nl.
fn dequant_iq4_xs(bytes: &[u8]) -> Vec<f32> {
    let kv = &KVALUES_IQ4NL_RAW;
    let nb = bytes.len() / 136;
    let mut out = vec![0.0f32; nb * 256];
    for i in 0..nb {
        let blk = &bytes[i * 136..i * 136 + 136];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let base = i * 256;
        for ib in 0..8usize {
            let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32)
                | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
            let dl = d * (ls - 32) as f32;
            let q = &qs[ib * 16..ib * 16 + 16];
            for j in 0..16usize {
                out[base + ib * 32 + j] = dl * kv[(q[j] & 0xf) as usize] as f32;
                out[base + ib * 32 + 16 + j] = dl * kv[(q[j] >> 4) as usize] as f32;
            }
        }
    }
    out
}

const IQ1S_DELTA: f32 = 0.125;

/// `block_iq1_s` (50 B, 256 w): d(half, 0..2) qs[32](2..34) qh[16]u16(34..50).
/// Per ib (8 of them): dl = d*(2*((qh>>12)&7)+1); delta from bit 15;
/// 4 grids per ib indexed `qs[l] | (((qh>>3l)&7)<<8)` into iq1s_grid (u64 →
/// 8×i8); y = dl*(grid[j]+delta).
///
/// Public for the same reason as [`dequant_q2_k`]: Kimi-K3's expert tensors are
/// IQ1_S, and `engine_ascend` reaches this through `dequant_blocks`.
pub fn dequant_iq1_s(bytes: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0f32; bytes.len() / 50 * 256];
    dequant_iq1_s_into(bytes, &mut out);
    out
}

/// [`dequant_iq1_s`] writing into a caller-owned buffer instead of a fresh
/// `Vec`, so ONE buffer can serve every row a worker decodes.
///
/// `out.len()` must be `bytes.len() / 50 * 256`; a shorter buffer decodes only
/// the whole blocks that fit in it. The element arithmetic and the write ORDER
/// are identical to the allocating form -- it is the same loop indexing rather
/// than pushing -- which is what keeps the streamed matvec bit-identical to the
/// materialising route (`matvec_quant_rows_is_bit_identical_to_dequant_then_matvec`,
/// and `dequant_iq1_s_into_agrees_with_the_allocating_decoder` for this pair).
pub fn dequant_iq1_s_into(bytes: &[u8], out: &mut [f32]) {
    let grid = iq1s_grid_tbl();
    let nb = (bytes.len() / 50).min(out.len() / 256);
    for i in 0..nb {
        let blk = &bytes[i * 50..i * 50 + 50];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        let mut qh = [0u16; 8];
        for j in 0..8 {
            qh[j] = u16::from_le_bytes([blk[34 + 2 * j], blk[34 + 2 * j + 1]]);
        }
        for ib in 0..8usize {
            let dl = d * (2 * ((qh[ib] >> 12) & 7) + 1) as f32;
            let delta = if qh[ib] & 0x8000 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4usize {
                let gi = qs[4 * ib + l] as usize | (((qh[ib] >> (3 * l)) & 7) as usize) << 8;
                let g = grid[gi].to_le_bytes();
                // i*256 + ib*32 + l*8 is exactly the push order of the
                // allocating form, so the two write the same element order.
                let base = i * 256 + ib * 32 + l * 8;
                for j in 0..8usize {
                    out[base + j] = dl * ((g[j] as i8) as f32 + delta);
                }
            }
        }
    }
}

/// The fused MXFP4 dot, at the reasoning `dot_iq1s_f64` sets out.
///
/// Every DS4 expert projection is MXFP4, and that type had NO into-slice decoder, so
/// `dequant_blocks_into` materialised each row through `dequant_mxfp4`'s fresh Vec and copied it
/// -- an allocation plus two passes over 4096 f32 per row, for 774 launches x ~384 jobs per token.
/// Fusing removes the plane entirely; the arithmetic is unchanged, which is what the bit-identity
/// test beside this pins: `d * tab[code]` rounds in f32 exactly as the decoder does, and the f64
/// products are accumulated in the decoder's element order (the low-nibble half of each block,
/// then the high-nibble half).
fn dot_mxfp4_f64(row_bytes: &[u8], x: &[f32]) -> f32 {
    const QK: usize = 32;
    const BLK: usize = 17;
    let nb = x.len() / QK;
    debug_assert_eq!(row_bytes.len(), nb * BLK);
    let mut acc = 0.0f64;
    for ib in 0..nb {
        let blk = &row_bytes[ib * BLK..(ib + 1) * BLK];
        let d = e8m0_to_f32(blk[0]);
        let qs = &blk[1..BLK];
        let base = ib * QK;
        for (j, &q) in qs.iter().enumerate() {
            let w = d * MXFP4_VALUES[(q & 0x0f) as usize];
            acc += w as f64 * x[base + j] as f64;
        }
        for (j, &q) in qs.iter().enumerate() {
            let w = d * MXFP4_VALUES[(q >> 4) as usize];
            acc += w as f64 * x[base + QK / 2 + j] as f64;
        }
    }
    acc as f32
}

/// NEON decode+dot for one MXFP4 row, reading the GGUF block layout directly.
///
/// Each 32-value block is one e8m0 scale byte plus 16 nibble bytes. `vqtbl1q_s8` resolves a byte
/// of nibbles against the 16 code points, so the decode and the multiply-accumulate never leave
/// the vector unit; the table holds TWICE the FP4 value, so half the block scale folds the
/// doubling back exactly (all 16 code points are half-integers).
///
/// f32 accumulation, four lanes at a time: NOT bit-identical to `dot_mxfp4_f64`'s scalar f64
/// reduction, which is why the caller gates it by `DS4_MXFP4_NEON` instead of making it default.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_mxfp4_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    const QK: usize = 32;
    const BLK: usize = 17;
    let nb = x.len() / QK;
    debug_assert_eq!(row_bytes.len(), nb * BLK);
    let tab: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    let tabv = vld1q_s8(tab.as_ptr());
    // Four independent accumulator chains: one accumulator for all eight FMAs per block is a
    // serial 4-cycle-latency chain, and this loop is latency-bound, not throughput-bound.
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    for g in 0..nb {
        let blk = row_bytes.as_ptr().add(g * BLK);
        let e = *blk;
        let d = 0.5
            * f32::from_bits(match e {
                0 => 0x0040_0000,
                255 => 0,
                other => (other as u32) << 23,
            });
        let q = vld1q_u8(blk.add(1));
        let lo = vqtbl1q_s8(tabv, vandq_u8(q, vdupq_n_u8(0x0F)));
        let hi = vqtbl1q_s8(tabv, vshrq_n_u8(q, 4));
        let xp = x.as_ptr().add(g * QK);
        for (vals, xbase) in [(lo, xp), (hi, xp.add(16))] {
            let w0 = vmovl_s8(vget_low_s8(vals));  // i16x8
            let w1 = vmovl_s8(vget_high_s8(vals)); // i16x8
            let f0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), d);
            let f1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w0))), d);
            let f2 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), d);
            let f3 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(w1))), d);
            a0 = vfmaq_f32(a0, f0, vld1q_f32(xbase));
            a1 = vfmaq_f32(a1, f1, vld1q_f32(xbase.add(4)));
            a2 = vfmaq_f32(a2, f2, vld1q_f32(xbase.add(8)));
            a3 = vfmaq_f32(a3, f3, vld1q_f32(xbase.add(12)));
        }
    }
    vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
}

/// The NEON dot where the target has it, and the f64 dot everywhere else.
#[inline]
fn dot_mxfp4_neon_or_f64(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { dot_mxfp4_neon(row_bytes, x) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_mxfp4_f64(row_bytes, x)
    }
}

/// Dot product of one IQ1_S-encoded row with an f32 input vector, with NO f32
/// plane: each decoded element is consumed into the accumulator where it is
/// produced. `row_bytes` is exactly `(x.len() / 256) * 50` bytes of blocks.
///
/// BIT-IDENTICAL to decode-then-dot under the default reduction, which is what
/// lets [`matvec_quant_rows`] dispatch here without moving an output bit:
///   * the per-element expression is the same one [`dequant_iq1_s`] evaluates,
///   * the grid emits elements in ascending k, and this accumulates in that
///     same order into the same f64 accumulator as `row_dot`,
///   * storing an f32 to memory and reloading it is exact, so the only thing
///     the materialising route adds is where the f32 lives.
/// Held by `dot_iq1s_f64_is_bit_identical_to_decode_then_dot` and by
/// `matvec_quant_rows_is_bit_identical_to_dequant_then_matvec`, whose IQ1_S
/// cases now take this path.
///
/// NOT used under `DS4_MATVEC_F32_FIDELITY=1`: that arm folds eight f32 lanes
/// (`forward::dot_f32_antirez`) and this scalar f64 order would not reproduce
/// it, so the materialising route stays for that setting.
///
/// Why it exists: round 248 measured 81.1 s of per-row decode plus 29.8 s of
/// per-row dot per token over 22.65 G elements, with only 6% of the decode half
/// attributable to the allocator. The rest is this arithmetic plus the 20 KiB
/// f32 plane each row writes and the dot reads back; this form removes the
/// plane and keeps the arithmetic.

fn dot_iq1s_f64(row_bytes: &[u8], x: &[f32]) -> f32 {
    let grid = iq1s_grid_tbl();
    let nb = x.len() / 256;
    debug_assert_eq!(row_bytes.len(), nb * 50);
    let mut acc = 0.0f64;
    for i in 0..nb {
        let blk = &row_bytes[i * 50..i * 50 + 50];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..34];
        for ib in 0..8usize {
            let qhv = u16::from_le_bytes([blk[34 + 2 * ib], blk[34 + 2 * ib + 1]]);
            let dl = d * (2 * ((qhv >> 12) & 7) + 1) as f32;
            let delta = if qhv & 0x8000 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4usize {
                let gi = qs[4 * ib + l] as usize | (((qhv >> (3 * l)) & 7) as usize) << 8;
                let g = grid[gi].to_le_bytes();
                let xb = i * 256 + ib * 32 + l * 8;
                for j in 0..8usize {
                    let w = dl * ((g[j] as i8) as f32 + delta);
                    acc += w as f64 * x[xb + j] as f64;
                }
            }
        }
    }
    acc as f32
}

/// The IQ2_XXS analogue of [`dot_iq1s_f64`]: accumulate where you decode, with no f32
/// plane.
///
/// BIT-IDENTICAL to decode-then-dot under the default reduction, by the same argument:
///   * the per-element expression is the one [`dequant_iq2_xxs`] evaluates,
///     `dl * (grid_bytes[i] as i8) as f32 * s`,
///   * that function emits elements in ascending k and this accumulates in the same
///     order into the same f64 accumulator `row_dot` uses,
///   * storing an f32 and reloading it is exact, so the materialising route differs
///     only in where the f32 lives.
/// Held by `dot_iq2xxs_f64_is_bit_identical_to_decode_then_dot`.
///
/// Why it exists: the fused path was gated on IQ1_S alone, and the pinned V4.1-Flash-1017
/// build stores a third of its expert tensors as IQ2_XXS -- the run reports the tables as
/// [(IQ1_S, IQ1_S, IQ1_S), (IQ1_S, IQ1_S, IQ2_XXS), (IQ2_XXS, IQ2_XXS, IQ2_XXS)]. Round
/// 273 measured those rows paying 560.2 us of dequantisation plus a 217.1 us dot per job
/// against 655.6 us for a fused one, which is 26.36% of the timed decode.
///
/// NOT used under `DS4_MATVEC_F32_FIDELITY=1`, for the reason `dot_iq1s_f64` gives: that
/// arm folds eight f32 lanes and this scalar f64 order would not reproduce it.
fn dot_iq2xxs_f64(row_bytes: &[u8], x: &[f32]) -> f32 {
    let grid = iq2xxs_grid_tbl();
    let ksigns = &KSIGNS_IQ2XS_RAW;
    let nb = x.len() / 256;
    debug_assert_eq!(row_bytes.len(), nb * 66);
    let mut acc = 0.0f64;
    for ib in 0..nb {
        let blk = &row_bytes[ib * 66..ib * 66 + 66];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut qs = [0u16; 32];
        for i in 0..32 {
            qs[i] = u16::from_le_bytes([blk[2 + 2 * i], blk[2 + 2 * i + 1]]);
        }
        for ib32 in 0..8usize {
            let q2 = &qs[4 * ib32..4 * ib32 + 4];
            let aux32_g = (q2[0] as u32) | ((q2[1] as u32) << 16);
            let aux32_s = (q2[2] as u32) | ((q2[3] as u32) << 16);
            let aux8 = aux32_g.to_le_bytes();
            let dl = d * (0.5 + (aux32_s >> 28) as f32) * 0.25;
            for k in 0..4usize {
                let grid_bytes = grid[aux8[k] as usize].to_le_bytes();
                let signs = ksigns[((aux32_s >> (7 * k)) & 127) as usize];
                let xb = ib * 256 + ib32 * 32 + k * 8;
                for i in 0..8 {
                    let s = if (signs & (1u8 << i)) != 0 { -1.0f32 } else { 1.0f32 };
                    let w = dl * (grid_bytes[i] as i8) as f32 * s;
                    acc += w as f64 * x[xb + i] as f64;
                }
            }
        }
    }
    acc as f32
}

/// `block_iq1_m` (56 B, 256 w): qs[32](0..32) qh[16](32..48) scales[4]u16(48..56).
/// Per ggml dequantize_row_iq1_m.
fn dequant_iq1_m(bytes: &[u8]) -> Vec<f32> {
    let grid = iq1s_grid_tbl();
    let nb = bytes.len() / 56;
    let mut out = Vec::with_capacity(nb * 256);
    for i in 0..nb {
        let blk = &bytes[i * 56..i * 56 + 56];
        let qs_all = &blk[0..32];
        let qh_all = &blk[32..48];
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        // super-block scale d from the 4×4 high nibbles.
        let dbits =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d = f16_bits_to_f32(dbits);
        let mut qs = qs_all;
        let mut qh = qh_all;
        for ib in 0..8usize {
            let dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 0x7) + 1) as f32;
            let dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1) as f32;
            let idx = [
                qs[0] as usize | ((qh[0] as usize) << 8 & 0x700),
                qs[1] as usize | ((qh[0] as usize) << 4 & 0x700),
                qs[2] as usize | ((qh[1] as usize) << 8 & 0x700),
                qs[3] as usize | ((qh[1] as usize) << 4 & 0x700),
            ];
            let delta = [
                if qh[0] & 0x08 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh[0] & 0x80 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh[1] & 0x08 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if qh[1] & 0x80 != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
            ];
            for l in 0..2usize {
                let g = grid[idx[l]].to_le_bytes();
                for j in 0..8usize {
                    out.push(dl1 * ((g[j] as i8) as f32 + delta[l]));
                }
            }
            for l in 2..4usize {
                let g = grid[idx[l]].to_le_bytes();
                for j in 0..8usize {
                    out.push(dl2 * ((g[j] as i8) as f32 + delta[l]));
                }
            }
            qs = &qs[4..];
            qh = &qh[2..];
        }
    }
    out
}

// ============================ GGUF name mapping ============================

/// Map a logical weight to its GGUF tensor name. `layer == usize::MAX` for
/// globals. Returns the GGUF name; the streaming forward then dequant-streams it.
pub fn gguf_name(layer: usize, role: &str) -> String {
    match role {
        // globals
        "embed" => "token_embd.weight".into(),
        "final_norm" => "output_norm.weight".into(),
        // ROUND 496: the hyper-connection coefficient predictors, one set per block per sublayer.
        // `hc_*_fn` is [hidden * hc_count, 2n + n*n] -- for GLM-5.3-Flash [16384, 24] with n = 4,
        // because the coefficients are predicted from the WHOLE FLATTENED state and not from one
        // stream. Getting that width wrong is the first of four misreadings hyper_connection.rs
        // records against this layout.
        "hc_attn_fn" => format!("blk.{layer}.hc_attn_fn.weight"),
        "hc_attn_base" => format!("blk.{layer}.hc_attn_base.weight"),
        "hc_attn_scale" => format!("blk.{layer}.hc_attn_scale.weight"),
        "hc_ffn_fn" => format!("blk.{layer}.hc_ffn_fn.weight"),
        "hc_ffn_base" => format!("blk.{layer}.hc_ffn_base.weight"),
        "hc_ffn_scale" => format!("blk.{layer}.hc_ffn_scale.weight"),
        "lm_head" => "output.weight".into(),
        // per-layer norms
        "input_layernorm" => format!("blk.{layer}.attn_norm.weight"),
        "post_attention_layernorm" => format!("blk.{layer}.ffn_norm.weight"),
        // MLA
        "q_a_proj" => format!("blk.{layer}.attn_q_a.weight"),
        "q_a_layernorm" => format!("blk.{layer}.attn_q_a_norm.weight"),
        "q_b_proj" => format!("blk.{layer}.attn_q_b.weight"),
        "kv_a_proj_with_mqa" => format!("blk.{layer}.attn_kv_a_mqa.weight"),
        "kv_a_layernorm" => format!("blk.{layer}.attn_kv_a_norm.weight"),
        "k_b" => format!("blk.{layer}.attn_k_b.weight"),
        "v_b" => format!("blk.{layer}.attn_v_b.weight"),
        "o_proj" => format!("blk.{layer}.attn_output.weight"),
        // indexer (DSA)
        "indexer_wq_b" => format!("blk.{layer}.indexer.attn_q_b.weight"),
        "indexer_wk" => format!("blk.{layer}.indexer.attn_k.weight"),
        "indexer_k_norm_w" => format!("blk.{layer}.indexer.k_norm.weight"),
        "indexer_k_norm_b" => format!("blk.{layer}.indexer.k_norm.bias"),
        "indexer_weights_proj" => format!("blk.{layer}.indexer.proj.weight"),
        // MoE
        "moe_router" => format!("blk.{layer}.ffn_gate_inp.weight"),
        "moe_router_bias" => format!("blk.{layer}.exp_probs_b.bias"),
        "moe_gate_exps" => format!("blk.{layer}.ffn_gate_exps.weight"),
        "moe_up_exps" => format!("blk.{layer}.ffn_up_exps.weight"),
        "moe_down_exps" => format!("blk.{layer}.ffn_down_exps.weight"),
        "moe_gate_shexp" => format!("blk.{layer}.ffn_gate_shexp.weight"),
        "moe_up_shexp" => format!("blk.{layer}.ffn_up_shexp.weight"),
        "moe_down_shexp" => format!("blk.{layer}.ffn_down_shexp.weight"),
        // dense FFN (first_k_dense_replace layers)
        "ffn_gate" => format!("blk.{layer}.ffn_gate.weight"),
        "ffn_up" => format!("blk.{layer}.ffn_up.weight"),
        "ffn_down" => format!("blk.{layer}.ffn_down.weight"),
        other => panic!("gguf_name: unknown role {other}"),
    }
}

// ============================ fused Q2_K matvec ===========================
// Inline-dequant dot product: reads Q2_K blocks directly from the mmap and
// computes the row dot product in one pass, accumulating in f64. Avoids
// materializing the full f32 weight matrix (12x less memory read).

/// Dot product of one Q2_K-encoded row with an f32 input vector.
/// `row_bytes` is exactly `(d_in / 256) * 84` bytes of Q2_K blocks.
#[cfg(target_arch = "aarch64")]
fn dot_q2k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let d_in = x.len();
    let nb = d_in / 256;
    debug_assert_eq!(row_bytes.len(), nb * 84);
    let mut acc_v = unsafe { vdupq_n_f32(0.0) };
    for ib in 0..nb {
        let blk = &row_bytes[ib * 84..ib * 84 + 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let x_base = ib * 256;
        // Each packed 16-byte slice contains four 2-bit planes, reused by four
        // sub-blocks. Load the two slices once per eight sub-blocks rather than
        // reloading them for every plane (three fewer packed loads per slice).
        for group in 0..2usize {
            let first_sb = group * 8;
            let q_base = group * 32;
            unsafe {
                let packed0 = vld1q_u8(qs.as_ptr().add(q_base));
                let packed1 = vld1q_u8(qs.as_ptr().add(q_base + 16));
                for (within, packed) in [(0usize, packed0), (1, packed1)] {
                    for plane in 0..4usize {
                        let i_sb = first_sb + within + plane * 2;
                        let sc = scales[i_sb];
                        let dl = d * (sc & 0x0F) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        let shift = (plane * 2) as u8;
                        let mask_v = vdupq_n_u8(0x03u8 << shift);
                        let masked = vandq_u8(packed, mask_v);
                        let shifted = match shift {
                            0 => masked,
                            2 => vshrq_n_u8::<2>(masked),
                            4 => vshrq_n_u8::<4>(masked),
                            _ => vshrq_n_u8::<6>(masked),
                        };
                        let lo16 = vmovl_u8(vget_low_u8(shifted));
                        let hi16 = vmovl_u8(vget_high_u8(shifted));
                        let g0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
                        let g1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
                        let g2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
                        let g3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
                        let dl_v = vdupq_n_f32(dl);
                        let ml_v = vdupq_n_f32(ml);
                        let xp = x.as_ptr().add(x_base + i_sb * 16);
                        acc_v = vfmaq_f32(acc_v, vsubq_f32(vmulq_f32(dl_v, g0), ml_v), vld1q_f32(xp));
                        acc_v = vfmaq_f32(acc_v, vsubq_f32(vmulq_f32(dl_v, g1), ml_v), vld1q_f32(xp.add(4)));
                        acc_v = vfmaq_f32(acc_v, vsubq_f32(vmulq_f32(dl_v, g2), ml_v), vld1q_f32(xp.add(8)));
                        acc_v = vfmaq_f32(acc_v, vsubq_f32(vmulq_f32(dl_v, g3), ml_v), vld1q_f32(xp.add(12)));
                    }
                }
            }
        }
    }
    unsafe { vaddvq_f32(acc_v) }
}

#[cfg(not(target_arch = "aarch64"))]
fn dot_q2k_f32(row_bytes: &[u8], x: &[f32]) -> f32 {
    let d_in = x.len();
    let nb = d_in / 256;
    debug_assert_eq!(row_bytes.len(), nb * 84);
    let mut acc = 0.0f32;
    for ib in 0..nb {
        let blk = &row_bytes[ib * 84..ib * 84 + 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let x_base = ib * 256;
        for i_sb in 0..16u32 {
            let sc = scales[i_sb as usize];
            let dl = d * (sc & 0x0F) as f32;
            let ml = dmin * (sc >> 4) as f32;
            let q_off = ((i_sb / 8) * 32 + (i_sb & 1) * 16) as usize;
            let bf = ((i_sb / 2) & 3) as u8;
            let shift = bf * 2;
            let mask: u8 = 0x03u8 << shift;
            let x_off = x_base + (i_sb as usize) * 16;
            let mut sub_acc = 0.0f32;
            for k in 0..16 {
                let v = ((qs[q_off + k] & mask) >> shift) as f32;
                sub_acc += (dl * v - ml) * x[x_off + k];
            }
            acc += sub_acc;
        }
    }
    acc
}

/// `d_out` rows of a Q2_K plane dotted against `x`, reading the blocks inline.
///
/// Same per-row dot as [`dot_q2k_f32`] (f32 NEON lanes, tolerance-equal to the f32-plane path,
/// not bit-equal to it), parallel over rows on the persistent pool. This is the no-f32-plane feed
/// for GLM-5.3-Flash attention: `blk.{l}.attn_{q,k,v,o}` are Q2_K, and the cached f32 planes the
/// decode reads instead are 12.5x the bytes (32 bits vs 2.5625) -- round 335 measured attention at
/// 1.3 s of a 2.4 s token.
pub fn matvec_q2k_raw(bytes: &[u8], x: &[f32], d_out: usize) -> Vec<f32> {
    let d_in = x.len();
    assert!(d_in > 0 && d_in % 256 == 0, "matvec_q2k_raw d_in {d_in} is not whole 256-blocks");
    let row_bytes = (d_in / 256) * 84;
    assert_eq!(
        bytes.len(),
        d_out * row_bytes,
        "matvec_q2k_raw: {} bytes is not {d_out} rows of {d_in}",
        bytes.len()
    );
    let mut out = vec![0.0f32; d_out];
    let n_jobs = crate::pool::width().min(d_out.div_ceil(8)).max(1);
    if n_jobs <= 1 {
        for r in 0..d_out {
            out[r] = dot_q2k_f32(&bytes[r * row_bytes..(r + 1) * row_bytes], x);
        }
        return out;
    }
    let chunk = d_out.div_ceil(n_jobs);
    let view = crate::pool::DisjointMut::new(out.as_mut_slice());
    crate::pool::par_for(n_jobs, &|c| {
        let start = c * chunk;
        if start >= d_out {
            return;
        }
        let end = (start + chunk).min(d_out);
        // SAFETY: job c owns rows [start, end) and distinct c give non-overlapping ranges.
        let slots = unsafe { view.range(start, end) };
        let sub = &bytes[start * row_bytes..end * row_bytes];
        for (r, slot) in slots.iter_mut().enumerate() {
            *slot = dot_q2k_f32(&sub[r * row_bytes..(r + 1) * row_bytes], x);
        }
    });
    out
}

/// Dot product of one Q8_0-encoded row (34-byte blocks: f16 scale + 32 i8) with `x`.
///
/// Four f32 accumulator lanes, the same shape as `dot_f32` on the dequantised plane, so this is
/// tolerance-equal to the f32-plane path and 3.76x fewer bytes off DRAM.
fn dot_q8_0_row(row_bytes: &[u8], x: &[f32]) -> f32 {
    const QK: usize = 32;
    const BLK: usize = 34;
    let nb = x.len() / QK;
    debug_assert_eq!(row_bytes.len(), nb * BLK);
    let mut acc0 = 0.0f32;
    let mut acc1 = 0.0f32;
    let mut acc2 = 0.0f32;
    let mut acc3 = 0.0f32;
    for ib in 0..nb {
        let blk = &row_bytes[ib * BLK..(ib + 1) * BLK];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..BLK];
        let xb = ib * QK;
        for j in 0..QK {
            // 8 lanes' worth per accumulator so the four chains stay independent.
            let term = d * (qs[j] as i8) as f32 * x[xb + j];
            match j & 3 {
                0 => acc0 += term,
                1 => acc1 += term,
                2 => acc2 += term,
                _ => acc3 += term,
            }
        }
    }
    (acc0 + acc1) + (acc2 + acc3)
}

/// NEON Q8_0 row dot: 32 i8 values per block widened in the vector unit and FMA'd against `x`.
///
/// NOT bit-equal to the scalar lanes (different reduction order), so it is a paired control
/// (`DS4_GLM_Q8_NEON=0` restores the scalar arm), like every other f32-lane fast path here.
#[cfg(target_arch = "aarch64")]
unsafe fn dot_q8_0_neon(row_bytes: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    const QK: usize = 32;
    const BLK: usize = 34;
    let nb = x.len() / QK;
    debug_assert_eq!(row_bytes.len(), nb * BLK);
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    for ib in 0..nb {
        let blk = row_bytes.as_ptr().add(ib * BLK);
        let d = f16_bits_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let d_v = vdupq_n_f32(d);
        let q_lo = vld1q_s8(blk.add(2) as *const i8);
        let q_hi = vld1q_s8(blk.add(18) as *const i8);
        let xp = x.as_ptr().add(ib * QK);
        let e0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(q_lo)))));
        let e1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vmovl_s8(vget_low_s8(q_lo)))));
        let e2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vget_high_s8(q_lo)))));
        let e3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vmovl_s8(vget_high_s8(q_lo)))));
        let e4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(q_hi)))));
        let e5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vmovl_s8(vget_low_s8(q_hi)))));
        let e6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vmovl_s8(vget_high_s8(q_hi)))));
        let e7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(vmovl_s8(vget_high_s8(q_hi)))));
        a0 = vfmaq_f32(a0, vmulq_f32(e0, d_v), vld1q_f32(xp));
        a1 = vfmaq_f32(a1, vmulq_f32(e1, d_v), vld1q_f32(xp.add(4)));
        a2 = vfmaq_f32(a2, vmulq_f32(e2, d_v), vld1q_f32(xp.add(8)));
        a3 = vfmaq_f32(a3, vmulq_f32(e3, d_v), vld1q_f32(xp.add(12)));
        a0 = vfmaq_f32(a0, vmulq_f32(e4, d_v), vld1q_f32(xp.add(16)));
        a1 = vfmaq_f32(a1, vmulq_f32(e5, d_v), vld1q_f32(xp.add(20)));
        a2 = vfmaq_f32(a2, vmulq_f32(e6, d_v), vld1q_f32(xp.add(24)));
        a3 = vfmaq_f32(a3, vmulq_f32(e7, d_v), vld1q_f32(xp.add(28)));
    }
    vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
}

/// TWO Q8_0 rows in one pass: two independent weight streams, one `x` load serving both.
///
/// Per-row accumulation order is IDENTICAL to [`dot_q8_0_neon`] -- same four accumulators, same
/// block order, same final tree -- so each returned value is BIT-EQUAL to dotting that row alone.
/// That is what makes this a scheduling change and not a numerics change, and it is asserted in
/// `q8_0_neon_two_row_pass_is_bit_equal_to_one_row_at_a_time`.
#[cfg(target_arch = "aarch64")]
unsafe fn dot_q8_0_neon_x2(row_a: &[u8], row_b: &[u8], x: &[f32]) -> (f32, f32) {
    use std::arch::aarch64::*;
    const QK: usize = 32;
    const BLK: usize = 34;
    let nb = x.len() / QK;
    debug_assert_eq!(row_a.len(), nb * BLK);
    debug_assert_eq!(row_b.len(), nb * BLK);
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut b0 = vdupq_n_f32(0.0);
    let mut b1 = vdupq_n_f32(0.0);
    let mut b2 = vdupq_n_f32(0.0);
    let mut b3 = vdupq_n_f32(0.0);
    for ib in 0..nb {
        // Both rows' blocks are issued before either is consumed, so the two cache-line
        // streams are outstanding at the same time -- the whole point of this variant.
        let pa = row_a.as_ptr().add(ib * BLK);
        let pb = row_b.as_ptr().add(ib * BLK);
        let da = vdupq_n_f32(f16_bits_to_f32(u16::from_le_bytes([*pa, *pa.add(1)])));
        let db = vdupq_n_f32(f16_bits_to_f32(u16::from_le_bytes([*pb, *pb.add(1)])));
        let qa_lo = vld1q_s8(pa.add(2) as *const i8);
        let qa_hi = vld1q_s8(pa.add(18) as *const i8);
        let qb_lo = vld1q_s8(pb.add(2) as *const i8);
        let qb_hi = vld1q_s8(pb.add(18) as *const i8);
        let xp = x.as_ptr().add(ib * QK);
        // ROUND 432, and the result is a NEGATIVE one worth leaving written down here.
        //
        // Two rows x 8 groups needs 8 x + 8 ea + 8 eb + 8 accumulators = 32 live vector values,
        // which is all of aarch64's NEON register file, so the compiler spills. Measured in the
        // emitted .s: 7 vector stores and 7 vector loads per iteration and a 384-byte frame,
        // against the single-row kernel's 2, 2 and 240.
        //
        // Staging the CONSUMPTION one 4-lane group at a time -- what this macro does -- was the
        // obvious source-level fix, and it CHANGED NOTHING: the regenerated assembly is identical
        // line for line, 7 spills and a 384-byte frame again. LLVM re-materialises the widenings
        // across the whole unrolled block whatever order the source asks for, so register pressure
        // here is not reachable from Rust. Do not try it again; the next lever would be fewer
        // accumulators per row, which changes the reduction order and costs the bit-equality
        // property below.
        //
        // That spill is judged NOT to be a confound for the device A/B, which is why the arm ships
        // as it is: the spill traffic targets the thread's own stack, L1-resident and warm, while
        // the hypothesis under test concerns DRAM-resident WEIGHT streams. Fourteen L1 accesses
        // per iteration do not set the pace of a kernel measured at 18 GB/s on 68 bytes of DRAM
        // weights per iteration. If the arm nevertheless comes back SLOWER on the device, revisit
        // this paragraph first -- it is the assumption most likely to be wrong.
        //
        // Both rows' blocks are loaded at the TOP of the iteration regardless, which is what keeps
        // two cache-line streams outstanding at once -- the point of the variant. Per-row
        // accumulation order is untouched (a0,a1,a2,a3 then a0,a1,a2,a3), and interleaving row b's
        // FMA between row a's does not change either row's own order, so bit-equality holds and
        // its test passes.
        macro_rules! grp {
            ($acc_a:ident, $acc_b:ident, $wa:expr, $wb:expr, $xoff:expr) => {{
                let xv = vld1q_f32(xp.add($xoff));
                $acc_a = vfmaq_f32($acc_a, vmulq_f32(vcvtq_f32_s32($wa), da), xv);
                $acc_b = vfmaq_f32($acc_b, vmulq_f32(vcvtq_f32_s32($wb), db), xv);
            }};
        }
        grp!(a0, b0, vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(qa_lo)))),
                     vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(qb_lo)))), 0);
        grp!(a1, b1, vmovl_s16(vget_high_s16(vmovl_s8(vget_low_s8(qa_lo)))),
                     vmovl_s16(vget_high_s16(vmovl_s8(vget_low_s8(qb_lo)))), 4);
        grp!(a2, b2, vmovl_s16(vget_low_s16(vmovl_s8(vget_high_s8(qa_lo)))),
                     vmovl_s16(vget_low_s16(vmovl_s8(vget_high_s8(qb_lo)))), 8);
        grp!(a3, b3, vmovl_s16(vget_high_s16(vmovl_s8(vget_high_s8(qa_lo)))),
                     vmovl_s16(vget_high_s16(vmovl_s8(vget_high_s8(qb_lo)))), 12);
        grp!(a0, b0, vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(qa_hi)))),
                     vmovl_s16(vget_low_s16(vmovl_s8(vget_low_s8(qb_hi)))), 16);
        grp!(a1, b1, vmovl_s16(vget_high_s16(vmovl_s8(vget_low_s8(qa_hi)))),
                     vmovl_s16(vget_high_s16(vmovl_s8(vget_low_s8(qb_hi)))), 20);
        grp!(a2, b2, vmovl_s16(vget_low_s16(vmovl_s8(vget_high_s8(qa_hi)))),
                     vmovl_s16(vget_low_s16(vmovl_s8(vget_high_s8(qb_hi)))), 24);
        grp!(a3, b3, vmovl_s16(vget_high_s16(vmovl_s8(vget_high_s8(qa_hi)))),
                     vmovl_s16(vget_high_s16(vmovl_s8(vget_high_s8(qb_hi)))), 28);
    }
    (
        vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))),
        vaddvq_f32(vaddq_f32(vaddq_f32(b0, b1), vaddq_f32(b2, b3))),
    )
}

/// Quantise the activation vector to int8 once per matvec: 32-element blocks, each sharing
/// one f32 scale `amax/127`, mirroring Q8_0's own block geometry so a block of weights and a
/// block of activations pair up with no reshaping.
///
/// ROUND 444. This is the cost the int8 arm pays ONCE per matvec to let every row dot run in
/// integer lanes; with `d_out` rows against one `x`, it amortises over `d_out` and is noise
/// at the widths this engine uses (d_out >= 512).
fn quantize_activations_q8(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    const QK: usize = 32;
    let nb = x.len() / QK;
    let mut xq = vec![0i8; nb * QK];
    let mut xd = vec![0.0f32; nb];
    for ib in 0..nb {
        let blk = &x[ib * QK..(ib + 1) * QK];
        let amax = blk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        // An all-zero block has no scale; leave it zero so the dot contributes nothing
        // rather than dividing by zero and writing NaNs into every row of the output.
        let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
        xd[ib] = scale;
        if scale == 0.0 {
            continue;
        }
        let inv = 1.0 / scale;
        for (j, v) in blk.iter().enumerate() {
            xq[ib * QK + j] = (v * inv).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (xq, xd)
}

/// One Q8_0 row against an int8-quantised activation vector, through the ARMv8.2 dot-product
/// instruction (`vdotq_s32`): two instructions carry a whole 32-element block, against the
/// f32 arm's eight widen-convert-multiply-FMA chains.
///
/// ROUND 444, and this kernel is DELIBERATELY NOT BIT-EQUAL to [`dot_q8_0_neon`]. Every other
/// fused reader in this file (`dot_q8_0_neon`, `dot_q8_0_neon_x2`, `dot_iq1s_f64`,
/// `dot_iq2xxs_f64`, `dot_mxfp4_f64`) is bit-identical to decode-then-dot and carries a test
/// saying so. This one quantises the ACTIVATIONS, which is a second lossy step the f32 arm
/// never takes, so it must be graded on TOLERANCE and must never be folded into those tests.
/// Round 439 measured the disagreement at about 1% of the output RMS, and rounds 439-440
/// measured the speed at 1.65-1.78x over the f32 arm, holding to 12 threads.
///
/// # Safety
/// `row_bytes` must hold `xq.len()/32` whole 34-byte Q8_0 blocks, `xd` one scale per block,
/// and the host must have the `dotprod` feature — [`glm_q8_i8_on`] checks it at runtime.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q8_0_neon_i8(row_bytes: &[u8], xq: &[i8], xd: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    const QK: usize = 32;
    const BLK: usize = 34;
    let nb = xq.len() / QK;
    debug_assert_eq!(row_bytes.len(), nb * BLK);
    debug_assert_eq!(xd.len(), nb);
    let mut acc = 0.0f32;
    for ib in 0..nb {
        let blk = row_bytes.as_ptr().add(ib * BLK);
        let d = f16_bits_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
        let xp = xq.as_ptr().add(ib * QK);
        // Both scales are per-block constants, so they stay OUTSIDE the integer dot and
        // multiply its reduced scalar once -- the whole point of the arm.
        let mut s = vdupq_n_s32(0);
        s = vdotq_s32(s, vld1q_s8(blk.add(2) as *const i8), vld1q_s8(xp));
        s = vdotq_s32(s, vld1q_s8(blk.add(18) as *const i8), vld1q_s8(xp.add(16)));
        acc += (vaddvq_s32(s) as f32) * d * *xd.get_unchecked(ib);
    }
    acc
}

/// A contiguous run of Q8_0 rows against a pre-quantised int8 activation vector.
#[cfg(target_arch = "aarch64")]
fn dot_rows_q8_0_i8(rows: &[u8], row_bytes: usize, xq: &[i8], xd: &[f32], out: &mut [f32]) {
    for (r, slot) in out.iter_mut().enumerate() {
        // SAFETY: glm_q8_i8_on() verified `dotprod` at runtime before this arm was selected.
        *slot = unsafe { dot_q8_0_neon_i8(&rows[r * row_bytes..(r + 1) * row_bytes], xq, xd) };
    }
}

/// The int8 activation arm for Q8_0 matvecs, OFF unless `DS4_GLM_Q8_I8=1`.
///
/// Default-off because it is the only reader here that changes the ARITHMETIC rather than the
/// schedule: it quantises the activations too, so its output is within a tolerance of the f32
/// arm's and not equal to it (see [`dot_q8_0_neon_i8`]). Also requires the `dotprod` feature,
/// checked once at runtime -- a host without it falls back to the f32 arm rather than faulting.
fn glm_q8_i8_on() -> bool {
    static V: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        if std::env::var("DS4_GLM_Q8_I8").ok().as_deref() != Some("1") {
            return false;
        }
        #[cfg(target_arch = "aarch64")]
        {
            std::arch::is_aarch64_feature_detected!("dotprod")
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            false
        }
    });
    *V
}

/// One Q8_0 row through the NEON arm when enabled, else the scalar lanes.
fn dot_q8_0_any(row_bytes: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if glm_q8_neon_on() {
        // SAFETY: NEON is mandatory on aarch64.
        return unsafe { dot_q8_0_neon(row_bytes, x) };
    }
    dot_q8_0_row(row_bytes, x)
}

/// A contiguous run of Q8_0 rows dotted against `x`, in row PAIRS when `DS4_GLM_Q8_ROWS2=1`.
///
/// Pairing is a scheduling choice only: each output is bit-equal to dotting its row alone
/// (see [`dot_q8_0_neon_x2`]), and an odd trailing row falls through to the single-row arm.
fn dot_rows_q8_0(rows: &[u8], row_bytes: usize, x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    if glm_q8_neon_on() && glm_q8_rows2_on() {
        let mut r = 0;
        while r + 1 < out.len() {
            // SAFETY: NEON is mandatory on aarch64, and both row slices are in bounds by the
            // caller's rows.len() == out.len() * row_bytes invariant.
            let (va, vb) = unsafe {
                dot_q8_0_neon_x2(
                    &rows[r * row_bytes..(r + 1) * row_bytes],
                    &rows[(r + 1) * row_bytes..(r + 2) * row_bytes],
                    x,
                )
            };
            out[r] = va;
            out[r + 1] = vb;
            r += 2;
        }
        if r < out.len() {
            out[r] = dot_q8_0_any(&rows[r * row_bytes..(r + 1) * row_bytes], x);
        }
        return;
    }
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = dot_q8_0_any(&rows[r * row_bytes..(r + 1) * row_bytes], x);
    }
}

/// One Q4_K row dotted against `x`, accumulating where it decodes: no f32 plane.
///
/// ROUND 446. Round 443's reader inventory found Q4_K to be the ONE quantisation in the
/// GLM-5.3-Flash checkpoint with no in-place reader -- `kda_q` and `kda_k`, 1.195 GiB per
/// token quantised and 8.500 GiB as f32. Those tensors belong to the KDA blocks the stream
/// does not implement yet, so this reader has no effect on today's decode; it exists so the
/// KDA port cannot land a correct model that moves 7.11x the bytes on 11.4% of the stream.
///
/// BIT-IDENTITY. The per-element expression is written exactly as [`dequant_q4_k`] writes it
/// -- `dl * nib as f32 - ml`, in f32, before the f64 multiply -- and the elements are visited
/// in the same order, which makes the test below a statement about the DECODE rather than
/// about summation.
///
/// ROUND 446 predicted that hoisting `dl` and `ml` out of the inner loop (accumulating
/// `sum(nib*x)` and `sum(x)` per sub-block, then scaling once) would break that identity, and
/// MEASURED THE OPPOSITE: on all 8192 rows of the real `blk.0.kda_q.weight` the hoisted form
/// is bit-identical. The reason is the f32 RETURN, not the algebra -- an f64 accumulator
/// carries ~53 bits and the result is rounded to 24, so a reassociation perturbing the sum at
/// the 1e-16 level is invisible at this width. So hoisting is a legitimate optimisation here,
/// but it is safe for a reason nothing in the code guarantees: hoisting while accumulating in
/// F32 would not be, and neither claim should be assumed for a wider row without re-measuring.
/// The per-element form is kept because it mirrors the dequantiser, not because it is forced.
fn dot_q4k_f64(row_bytes: &[u8], x: &[f32]) -> f32 {
    const BLK: usize = 144;
    let nb = x.len() / 256;
    debug_assert_eq!(row_bytes.len(), nb * BLK);
    let mut acc = 0.0f64;
    for ib in 0..nb {
        let blk = &row_bytes[ib * BLK..ib * BLK + BLK];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..BLK];
        let base = ib * 256;
        let mut i = 0usize;
        for i_sb in 0..8usize {
            let (sc, mn) = q4k_get_scale_min(scales, i_sb);
            let dl = d * sc as f32;
            let ml = dmin * mn as f32;
            // Two sub-blocks share one 32-byte nibble slice: the even one takes the low
            // nibbles, the odd one the high nibbles.
            let q = &qs[(i_sb / 2) * 32..(i_sb / 2) * 32 + 32];
            let hi = i_sb & 1;
            for k in 0..32 {
                let nib = if hi == 0 { q[k] & 0x0F } else { q[k] >> 4 };
                let w = dl * nib as f32 - ml;
                acc += (w as f64) * (x[base + i] as f64);
                i += 1;
            }
        }
    }
    acc as f32
}

/// A contiguous run of Q4_K rows dotted against `x`.
fn dot_rows_q4k(rows: &[u8], row_bytes: usize, x: &[f32], out: &mut [f32]) {
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = dot_q4k_f64(&rows[r * row_bytes..(r + 1) * row_bytes], x);
    }
}

/// `d_out` rows of a Q4_K plane dotted against `x`, reading blocks inline (no f32 plane).
pub fn matvec_q4_k_raw(bytes: &[u8], x: &[f32], d_out: usize) -> Vec<f32> {
    let d_in = x.len();
    assert!(d_in > 0 && d_in % 256 == 0, "matvec_q4_k_raw d_in {d_in} is not whole 256-blocks");
    let row_bytes = (d_in / 256) * 144;
    assert_eq!(
        bytes.len(),
        d_out * row_bytes,
        "matvec_q4_k_raw: {} bytes is not {d_out} rows of {d_in}",
        bytes.len()
    );
    let mut out = vec![0.0f32; d_out];
    let n_jobs = crate::pool::width().min(d_out.div_ceil(8)).max(1);
    if n_jobs <= 1 {
        dot_rows_q4k(bytes, row_bytes, x, &mut out);
        return out;
    }
    let chunk = d_out.div_ceil(n_jobs);
    let view = crate::pool::DisjointMut::new(out.as_mut_slice());
    crate::pool::par_for(n_jobs, &|c| {
        let start = c * chunk;
        if start >= d_out {
            return;
        }
        let end = (start + chunk).min(d_out);
        // SAFETY: job c owns rows [start, end) and distinct c give non-overlapping ranges.
        let slots = unsafe { view.range(start, end) };
        let sub = &bytes[start * row_bytes..end * row_bytes];
        dot_rows_q4k(sub, row_bytes, x, slots);
    });
    out
}

/// `d_out` rows of a Q8_0 plane dotted against `x`, reading blocks inline (no f32 plane).
pub fn matvec_q8_0_raw(bytes: &[u8], x: &[f32], d_out: usize) -> Vec<f32> {
    let d_in = x.len();
    assert!(d_in > 0 && d_in % 32 == 0, "matvec_q8_0_raw d_in {d_in} is not whole 32-blocks");
    let row_bytes = (d_in / 32) * 34;
    assert_eq!(
        bytes.len(),
        d_out * row_bytes,
        "matvec_q8_0_raw: {} bytes is not {d_out} rows of {d_in}",
        bytes.len()
    );
    let mut out = vec![0.0f32; d_out];
    // ROUND 444. The int8 activation arm quantises `x` ONCE here and then dots every row in
    // integer lanes; `None` is the f32 arm, unchanged and still the default. Doing it at this
    // level rather than inside the row kernel is what makes the quantisation amortise over
    // `d_out` rows instead of being paid per row.
    #[cfg(target_arch = "aarch64")]
    let xq8 = if glm_q8_i8_on() { Some(quantize_activations_q8(x)) } else { None };
    #[cfg(not(target_arch = "aarch64"))]
    let xq8: Option<(Vec<i8>, Vec<f32>)> = None;
    let n_jobs = crate::pool::width().min(d_out.div_ceil(8)).max(1);
    if n_jobs <= 1 {
        match &xq8 {
            #[cfg(target_arch = "aarch64")]
            Some((xq, xd)) => dot_rows_q8_0_i8(bytes, row_bytes, xq, xd, &mut out),
            #[cfg(not(target_arch = "aarch64"))]
            Some(_) => unreachable!("the int8 arm is aarch64-only"),
            None => dot_rows_q8_0(bytes, row_bytes, x, &mut out),
        }
        return out;
    }
    let chunk = d_out.div_ceil(n_jobs);
    let view = crate::pool::DisjointMut::new(out.as_mut_slice());
    crate::pool::par_for(n_jobs, &|c| {
        let start = c * chunk;
        if start >= d_out {
            return;
        }
        let end = (start + chunk).min(d_out);
        // SAFETY: job c owns rows [start, end) and distinct c give non-overlapping ranges.
        let slots = unsafe { view.range(start, end) };
        let sub = &bytes[start * row_bytes..end * row_bytes];
        match &xq8 {
            #[cfg(target_arch = "aarch64")]
            Some((xq, xd)) => dot_rows_q8_0_i8(sub, row_bytes, xq, xd, slots),
            #[cfg(not(target_arch = "aarch64"))]
            Some(_) => unreachable!("the int8 arm is aarch64-only"),
            None => dot_rows_q8_0(sub, row_bytes, x, slots),
        }
    });
    out
}

/// SwiGLU MLP operating directly on Q2_K-encoded expert weights (no f32
/// materialization). `gate_bytes`, `up_bytes` are [inter × hidden] in Q2_K;
/// `down_bytes` is [hidden × inter] in Q2_K.
/// ROUND 496: one sublayer's hyper-connection coefficients, with the three predictor tensors held
/// in the weight cache so a 1.5 MB dequant does not repeat on every token.
///
/// Mirrors examples/glm53_block0.rs exactly -- same call order, same arguments -- because the
/// block-by-block diff against that f64 driver is the only check that the ORDER of mix, sublayer
/// and recombine is right, and `hyper_connection.rs` states that its order is its author's reading
/// rather than something the checkpoint establishes. An "improvement" on one side alone would
/// destroy that comparison.
fn hc_params(
    cache: &mut Glm5KvCache,
    g: &ShardedGguf,
    layer: usize,
    roles: [&str; 3],
    streams: &[Vec<f64>],
    cfg: &DefaultsGlm5,
) -> Result<crate::hyper_connection::Params> {
    let fnn = gguf_name(layer, roles[0]);
    let bn = gguf_name(layer, roles[1]);
    let sn = gguf_name(layer, roles[2]);
    cache.ensure_attn_cached(&fnn, g, None)?;
    cache.ensure_attn_cached(&bn, g, None)?;
    cache.ensure_attn_cached(&sn, g, None)?;
    Ok(crate::hyper_connection::Params::predict_split(
        cache.attn_weight(&fnn),
        cache.attn_weight(&bn),
        cache.attn_weight(&sn),
        streams,
        cfg.hc_count,
        cfg.hc_iters,
        cfg.rms_norm_eps as f64,
        cfg.hc_eps as f64,
    ))
}

fn swiglu_mlp_q2k(
    x: &[f32],
    hidden: usize,
    inter: usize,
    gate_bytes: &[u8],
    up_bytes: &[u8],
    down_bytes: &[u8],
    max_threads: usize,
) -> Vec<f32> {
    // Fully fused gate+up+silu+down in a single thread::scope with one barrier.
    // Eliminates all inner thread spawn overhead beyond the initial creation.
    let d_in = x.len();
    let gu_rb = (d_in / 256) * 84;
    let dn_rb = (inter / 256) * 84;
    if inter < 64 || max_threads <= 1 {
        let mut act = vec![0.0f32; inter];
        for i in 0..inter {
            let gv = dot_q2k_f32(&gate_bytes[i * gu_rb..(i + 1) * gu_rb], x);
            let uv = dot_q2k_f32(&up_bytes[i * gu_rb..(i + 1) * gu_rb], x);
            act[i] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        return (0..hidden)
            .map(|i| dot_q2k_f32(&down_bytes[i * dn_rb..(i + 1) * dn_rb], &act))
            .collect();
    }
    let n_threads = max_threads;
    let gu_chunk = inter.div_ceil(n_threads);
    let dn_chunk = hidden.div_ceil(n_threads);
    let mut act = vec![0.0f32; inter];
    let mut out = vec![0.0f32; hidden];
    let barrier = std::sync::Barrier::new(n_threads);
    let act_ptr = act.as_mut_ptr() as usize;
    let out_ptr = out.as_mut_ptr() as usize;
    std::thread::scope(|s| {
        for t in 0..n_threads {
            let b = &barrier;
            s.spawn(move || {
                // Phase 1: gate+up → act[start..end] with SwiGLU inline.
                let start = t * gu_chunk;
                let end = (start + gu_chunk).min(inter);
                if start < inter {
                    let act = unsafe {
                        std::slice::from_raw_parts_mut(act_ptr as *mut f32, inter)
                    };
                    for i in start..end {
                        let gv = dot_q2k_f32(&gate_bytes[i * gu_rb..(i + 1) * gu_rb], x);
                        let uv = dot_q2k_f32(&up_bytes[i * gu_rb..(i + 1) * gu_rb], x);
                        act[i] = (gv / (1.0 + (-gv).exp())) * uv;
                    }
                }
                b.wait();
                // Phase 2: down projection out[m0..m1] = dot(down_row[m], act).
                let m0 = t * dn_chunk;
                let m1 = (m0 + dn_chunk).min(hidden);
                if m0 < hidden {
                    let act = unsafe {
                        std::slice::from_raw_parts(act_ptr as *const f32, inter)
                    };
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(out_ptr as *mut f32, hidden)
                    };
                    for m in m0..m1 {
                        out[m] = dot_q2k_f32(&down_bytes[m * dn_rb..(m + 1) * dn_rb], act);
                    }
                }
            });
        }
    });
    out
}

/// The shared expert's cached f32 planes: `gate`/`up` are `[inter, hidden]`, `down` is
/// `[hidden, inter]`.
#[derive(Clone, Copy)]
struct SharedF32<'a> {
    gate: &'a [f32],
    up: &'a [f32],
    down: &'a [f32],
    inter: usize,
}

/// The shared expert's planes read from the CHECKPOINT blocks (Q8_0/Q2_K), the same no-f32-plane
/// rule the attention projections use. Round 345: the f32 planes were ~100 MB per layer of
/// dequantisation at warm-up (4.5 GB over 45 layers) and that warm-up was most of the 44 s prefill.
#[derive(Clone, Copy)]
struct RawShared<'a> {
    gate: (&'a [u8], GgmlType),
    up: (&'a [u8], GgmlType),
    down: (&'a [u8], GgmlType),
    inter: usize,
}

#[derive(Clone, Copy)]
enum SharedExpert<'a> {
    F32(SharedF32<'a>),
    Raw(RawShared<'a>),
}

impl SharedExpert<'_> {
    fn inter(&self) -> usize {
        match self {
            SharedExpert::F32(s) => s.inter,
            SharedExpert::Raw(s) => s.inter,
        }
    }
}

/// One raw row dot for whichever block type the shared expert carries.
fn dot_raw_row(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    match ty {
        GgmlType::Q8_0 => dot_q8_0_any(row, x),
        _ => dot_q2k_f32(row, x),
    }
}

/// Every Q2_K expert of one layer AND the shared expert in TWO pool submissions: gate+up for all
/// of them with the SwiGLU fold, then down for all of them.
///
/// Values are bit-identical to [`swiglu_mlp_q2k`] / [`crate::glm5_ref::swiglu_mlp_fused`] per
/// expert (same per-row dot, same `g/(1+exp(-g))*u`), so the switch is a scheduling change and the
/// decoded tokens must not move. What it removes: one `thread::scope` plus `thr_per_expert`
/// threads and two barriers per expert, and the shared expert's own scope-spawned `linear()`.
/// ROUND 518: CPU ATTRIBUTION INSIDE THE TWO EXPERT WAVES.
///
/// Why this exists. Round 517 built a single-core instrument for the shipping Q2_K row dot and
/// measured it at 3.000 GMAC per CPU-second, against the decode MoE bucket's 0.586 -- 5.12x. At
/// the isolated rate, a token's 9.513 GMAC of expert arithmetic would cost 3.17 s of CPU and the
/// bucket measures 16.22 s, so the row dots account for 19.6% of it and the other 80.4% had never
/// been attributed to anything. Round 514 bracketed attention against the MLP and the MoE
/// sub-bucket against the dense FFN, and stopped at the boundary of this function.
///
/// Why a thread clock per JOB, and why that is not round 513's refuted instrument. The caller's
/// thread clock reads 1.8% of this bucket because the work is on pool workers -- that is round
/// 514's measurement and the reason the process clock was introduced. But the process clock sums
/// EVERY thread, so from outside it cannot tell a routed expert's job from the shared expert's.
/// Inside a job the thread clock is exact: the job's work is on the worker that runs it, there is
/// no nesting, and `par_for` hands each job to exactly one worker. Summing per-job deltas
/// therefore reconstructs the same total the process clock sees from outside, split by job class
/// -- and the round-518 record reports that IDENTITY before it reports any share, because a share
/// of an unverified total is the error shape this campaign has retracted four times.
///
/// Why globals. The split is read once per token by the profiler that already owns the `[mlp-cpu]`
/// line, there is exactly one decode stream in a process, and the alternative is threading an
/// accumulator through four call sites of a function whose signature is otherwise stable. Every
/// write is behind the `prof` flag, so a normal run pays nothing but the flag test.
pub static MOE_CPU_ROUTED_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_CPU_SHARED_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_JOBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Zero the per-job accumulators. Called once per token by the profiler, never in a normal run.
/// ROUND 524: PAGE-FAULT COUNTERS, because round 523's largest number has no mechanism.
///
/// Round 523 measured the summed fallback-expert wall at 3.4x to 12.3x the process CPU for the
/// same bucket, decaying monotonically across eight tokens (12.28, 8.59, 5.05, 5.12, 6.27, 3.75,
/// 3.74, 3.38) while `moe_proc` showed no trend. The expert threads are off-core for most of their
/// wall. The leading candidate was page-in of expert weights from a 96.5 GB mmap -- each token
/// routes to a different random 8 of 288 experts across 42 blocks -- supported by round 516's
/// independently measured 5.9x cold-versus-warm penalty on this same file. But there was no fault
/// measurement, and contention produces off-core time too.
///
/// `getrusage(RUSAGE_SELF)` separates the two candidates this campaign cannot otherwise tell
/// apart:
///   - `ru_majflt` and `ru_inblock` count faults that needed I/O: checkpoint page-in.
///   - `ru_minflt` counts faults served without I/O, which a fresh 32 MiB plane allocation also
///     produces -- and allocation happens identically on EVERY token, so minflt should not decay
///     with token index while checkpoint page-in should.
///
/// RUSAGE_SELF is process-wide, so other threads' faults land in the delta. That is the right
/// choice here rather than a limitation: RUSAGE_THREAD does not exist on macOS, and a per-thread
/// count on the calling thread would miss the dequant worker threads, which are exactly the ones
/// suspected of faulting.
///
/// A fault COUNT is not a time. The per-fault cost on this box is unmeasured and depends on
/// whether the page comes from the unified buffer cache or the SSD, so these counters establish
/// whether page-in happens at the scale the stall requires -- not how many milliseconds it costs.
#[derive(Clone, Copy, Default)]
pub struct FaultCounts {
    pub minflt: u64,
    pub majflt: u64,
    pub inblock: u64,
}

/// Read the process's fault counters. Returns zeroes if the call fails, which is indistinguishable
/// from a quiet process -- so a reader must treat an all-zero DELTA as "no faults or no counter",
/// and `getrusage` failing on this platform would show as every delta being zero.
pub static FAULTS_BASE_MIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FAULTS_BASE_MAJ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static FAULTS_BASE_INB: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Snapshot the fault counters as the baseline for the next delta. Called where the per-token
/// instruments are reset, which is a different scope from where they are printed.
pub fn faults_mark() {
    use std::sync::atomic::Ordering::Relaxed;
    let f = read_faults();
    FAULTS_BASE_MIN.store(f.minflt, Relaxed);
    FAULTS_BASE_MAJ.store(f.majflt, Relaxed);
    FAULTS_BASE_INB.store(f.inblock, Relaxed);
}

/// `(minflt, majflt, inblock)` since the last [`faults_mark`].
pub fn faults_delta() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let f = read_faults();
    (
        f.minflt.saturating_sub(FAULTS_BASE_MIN.load(Relaxed)),
        f.majflt.saturating_sub(FAULTS_BASE_MAJ.load(Relaxed)),
        f.inblock.saturating_sub(FAULTS_BASE_INB.load(Relaxed)),
    )
}

pub fn read_faults() -> FaultCounts {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    if rc != 0 {
        return FaultCounts::default();
    }
    FaultCounts {
        minflt: ru.ru_minflt as u64,
        majflt: ru.ru_majflt as u64,
        inblock: ru.ru_inblock as u64,
    }
}

/// ROUND 523: PHASE SPLIT FOR THE ARM THAT ACTUALLY RUNS.
///
/// Round 518 built a per-job CPU split inside `moe_q2k_two_waves` and it reported jobs=0 on every
/// token, because this checkpoint's `ffn_gate_exps` and `ffn_up_exps` are IQ2_XXS, so `all_q2k` is
/// false and the decode takes the `thread::scope` fallback below instead. These counters are that
/// instrument, moved to the fallback.
///
/// WALL, not thread CPU. Round 522 measured thread CPU on a nesting caller reading 55476 GMAC per
/// CPU-second -- four orders of magnitude past any physical rate -- because
/// CLOCK_THREAD_CPUTIME_ID sees only the thread that spawns and joins, and both phases below
/// spawn: `dequant_blocks_with_threads` takes `thr_per` threads and `swiglu_mlp` reaches
/// `glm5_ref::linear`, which spawns about 20 of its own per matvec.
///
/// The JOB COUNT is kept deliberately. It is the field that made round 518's failure legible as
/// "the instrument did not run" rather than "the two clocks disagree by 100%", which would have
/// sent the next round hunting a clock bug.
pub static MOE_FB_DEQ_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_FB_MLP_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_FB_EXPERT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static MOE_FB_JOBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `(dequant_ns, mlp_ns, expert_ns, jobs)` summed over fallback expert jobs. `expert_ns` is each
/// job's whole wall, so `dequant + mlp` against `expert` is the identity check: a shortfall means
/// the fallback does work outside the two instrumented phases.
pub fn moe_fb_split_read() -> (u64, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        MOE_FB_DEQ_NS.load(Relaxed),
        MOE_FB_MLP_NS.load(Relaxed),
        MOE_FB_EXPERT_NS.load(Relaxed),
        MOE_FB_JOBS.load(Relaxed),
    )
}

pub fn moe_cpu_split_reset() {
    use std::sync::atomic::Ordering::Relaxed;
    MOE_FB_DEQ_NS.store(0, Relaxed);
    MOE_FB_MLP_NS.store(0, Relaxed);
    MOE_FB_EXPERT_NS.store(0, Relaxed);
    MOE_FB_JOBS.store(0, Relaxed);
    crate::glm5_ref::linear_prof_reset();
    MOE_CPU_ROUTED_NS.store(0, Relaxed);
    MOE_CPU_SHARED_NS.store(0, Relaxed);
    MOE_JOBS.store(0, Relaxed);
}

/// `(routed_ns, shared_ns, jobs)` accumulated since the last reset.
pub fn moe_cpu_split_read() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        MOE_CPU_ROUTED_NS.load(Relaxed),
        MOE_CPU_SHARED_NS.load(Relaxed),
        MOE_JOBS.load(Relaxed),
    )
}

/// Charge one job's on-core nanoseconds to the routed or the shared accumulator.
///
/// `Relaxed` is correct here and not a shortcut: these counters are read once, after both
/// `par_for` calls have joined, so the join is the synchronisation and no ordering between the
/// individual adds is needed or observable.
// ROUND 526: the live shared expert's plane provenance and cost.
//
// Round 518's `charge_moe_job` split sits in `moe_q2k_two_waves`, which never executes, so the
// shared-versus-routed split has been printed as `jobs=0 identity=0.0000 shared_share=NaN` for
// six rounds. These counters are on the LIVE closure instead.
//
// The provenance matters more than the timing. `attn_weight_cow` returns `Cow::Borrowed` only when
// `cache.attn_f32` holds the tensor; otherwise it is `Cow::Owned(dequant_name(...))` -- a fresh
// dequantisation of 25.17 M Q8_0 weights into 100.7 MB of f32, per layer, per token. Whether the
// shared expert is nearly free or costs 4.2 GB of dequantisation a token is decided entirely by
// which variant comes back, and that is a measurement, not something to read off the types.
pub static SH_BORROWED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SH_OWNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SH_ALLOC: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SH_CACHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// ROUND 529: memo for the shared expert's f32 planes, keyed by tensor name.
///
/// WHY: `owned=126` on 48 of 48 token observations (round 528) -- every shared plane is rebuilt
/// from Q8_0 every token, for weights that never change. That is 4.23 GB of dequantisation a
/// token, and round 527 measured the arithmetic at 67% of the shared expert's own wall.
///
/// COST: one plane is 4096 x 2048 x 4 = 33.6 MB, so all 126 are 4.23 GB resident -- exactly what
/// one token rebuilds, since each plane is used once per token. Beside a 96.5 GB mmapped
/// checkpoint that is real memory, so this is OFF by default and bounded by block index:
/// `DS4_SHEXP_CACHE_BLOCKS=N` caches blocks 0..N.
///
/// N IS AN ABSOLUTE LAYER INDEX, not a count of MoE blocks. GLM 5.3 spells its first
/// `first_k_dense_replace` = 3 blocks dense, so the 42 MoE blocks occupy layers 3..44 and N=42
/// covers 39 of them, not all 42. Round 529's gate caught this in its own test design -- it
/// predicted cached=126 at N=42 and measured 117 = 39 x 3. Pass N=46 (or any value past the
/// trunk) to cache every MoE block.
///
/// N is read once per plane fetch; the gate is the env var's absence, so a normal run pays one
/// `var_os` call and nothing else.
static SHEXP_MEMO: std::sync::OnceLock<std::sync::Mutex<
    std::collections::HashMap<String, std::sync::Arc<Vec<f32>>>>> = std::sync::OnceLock::new();

/// Serve a shared-expert plane from the memo, or dequantise and store it.
///
/// Returns `None` when caching is off for this block, leaving the caller on its original path --
/// so the uncached arm keeps byte-for-byte the same code it had before this round.
fn shexp_plane_cached(g: &ShardedGguf, name: &str, layer: usize) -> Option<std::sync::Arc<Vec<f32>>> {
    let n: usize = std::env::var("DS4_SHEXP_CACHE_BLOCKS").ok()?.parse().ok()?;
    if layer >= n {
        return None;
    }
    let memo = SHEXP_MEMO.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    // The lock is held across the dequantisation on a miss. That serialises concurrent misses for
    // DIFFERENT planes, which costs nothing here: the 42 blocks are visited in order, one block's
    // three planes are fetched by one thread, and after the first token every fetch is a hit.
    let mut guard = memo.lock().expect("shexp memo poisoned");
    if let Some(v) = guard.get(name) {
        SH_CACHED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Some(v.clone());
    }
    let v = std::sync::Arc::new(g.dequant_name(name).expect("shared expert plane"));
    guard.insert(name.to_string(), v.clone());
    Some(v)
}
pub static SH_WALL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SH_JOBS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Count one shared-expert plane by provenance: borrowed from the cache, or freshly dequantised.
fn charge_shared_plane(borrowed: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if borrowed { SH_BORROWED.fetch_add(1, Relaxed); } else { SH_OWNED.fetch_add(1, Relaxed); }
}

pub fn shared_prof_read() -> (u64, u64, u64, u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (SH_BORROWED.load(Relaxed), SH_OWNED.load(Relaxed), SH_WALL_NS.load(Relaxed),
     SH_JOBS.load(Relaxed), SH_ALLOC.load(Relaxed), SH_CACHED.load(Relaxed))
}

fn charge_moe_job(is_shared: bool, ns: u128) {
    use std::sync::atomic::Ordering::Relaxed;
    let ns = ns as u64;
    if is_shared {
        MOE_CPU_SHARED_NS.fetch_add(ns, Relaxed);
    } else {
        MOE_CPU_ROUTED_NS.fetch_add(ns, Relaxed);
    }
    MOE_JOBS.fetch_add(1, Relaxed);
}

fn moe_q2k_two_waves(
    x: &[f32],
    hidden: usize,
    inter: usize,
    experts: &[(&[u8], &[u8], &[u8])],
    shared: Option<SharedExpert<'_>>,
) -> (Vec<Vec<f32>>, Option<Vec<f32>>) {
    let gu_rb = (hidden / 256) * 84;
    let dn_rb = (inter / 256) * 84;
    let n = experts.len();
    let inter_sh = shared.map(|s| s.inter()).unwrap_or(0);
    // 16 rows per job: 8 gave 2048 jobs of one pass and 32 starved the down wave on some layers.
    const CHUNK: usize = 16;
    // Job range `[0, n)` is expert e; range `n` is the shared expert.
    let rows_of = |g: usize| if g == n { inter_sh } else { inter };

    let mut acts = vec![0.0f32; n * inter + inter_sh];
    {
        let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
        for g in 0..n + usize::from(shared.is_some()) {
            let rows = rows_of(g);
            let mut r = 0;
            while r < rows {
                let end = (r + CHUNK).min(rows);
                jobs.push((g, r, end));
                r = end;
            }
        }
        let view = crate::pool::DisjointMut::new(acts.as_mut_slice());
        let prof = glm_prof_on();
        crate::pool::par_for(jobs.len(), &|j| {
            let (g, r0, r1) = jobs[j];
            // ROUND 518: the job's own on-core time, charged to its group class. Zero clock calls
            // when the profiler is off.
            let c0 = if prof { thread_cpu_ns() } else { 0 };
            // SAFETY: each job owns rows [r0, r1) of its group's slice of `acts`.
            let slots = unsafe { view.range(if g == n { n * inter } else { g * inter } + r0, if g == n { n * inter } else { g * inter } + r1) };
            if g == n {
                let s = shared.expect("shared job without planes");
                match s {
                    SharedExpert::F32(s) => {
                        for (i, slot) in slots.iter_mut().enumerate() {
                            let r = r0 + i;
                            let gv = crate::glm5_ref::dot_f32(x, &s.gate[r * hidden..(r + 1) * hidden]);
                            let uv = crate::glm5_ref::dot_f32(x, &s.up[r * hidden..(r + 1) * hidden]);
                            *slot = crate::glm5_ref::silu(gv) * uv;
                        }
                    }
                    SharedExpert::Raw(s) => {
                        let (gb, gt) = s.gate;
                        let (ub, ut) = s.up;
                        let grb = raw_row_bytes(gt, hidden).expect("shared gate row");
                        let urb = raw_row_bytes(ut, hidden).expect("shared up row");
                        for (i, slot) in slots.iter_mut().enumerate() {
                            let r = r0 + i;
                            let gv = dot_raw_row(gt, &gb[r * grb..(r + 1) * grb], x);
                            let uv = dot_raw_row(ut, &ub[r * urb..(r + 1) * urb], x);
                            *slot = (gv / (1.0 + (-gv).exp())) * uv;
                        }
                    }
                }
            } else {
                let (gb, ub, _) = experts[g];
                for (i, slot) in slots.iter_mut().enumerate() {
                    let r = r0 + i;
                    let gv = dot_q2k_f32(&gb[r * gu_rb..(r + 1) * gu_rb], x);
                    let uv = dot_q2k_f32(&ub[r * gu_rb..(r + 1) * gu_rb], x);
                    *slot = (gv / (1.0 + (-gv).exp())) * uv;
                }
            }
            if prof {
                charge_moe_job(g == n, thread_cpu_ns().saturating_sub(c0));
            }
        });
    }

    let mut ys = vec![0.0f32; n * hidden + hidden];
    {
        let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
        for g in 0..n + usize::from(shared.is_some()) {
            // Every down plane, expert or shared, has `hidden` rows.
            let rows = hidden;
            let mut r = 0;
            while r < rows {
                let end = (r + CHUNK).min(rows);
                jobs.push((g, r, end));
                r = end;
            }
        }
        let view = crate::pool::DisjointMut::new(ys.as_mut_slice());
        let prof = glm_prof_on();
        crate::pool::par_for(jobs.len(), &|j| {
            let (g, r0, r1) = jobs[j];
            let c0 = if prof { thread_cpu_ns() } else { 0 };
            let base = if g == n { n * hidden } else { g * hidden };
            // SAFETY: each job owns rows [r0, r1) of its group's slice of `ys`; `acts` is read-only.
            let slots = unsafe { view.range(base + r0, base + r1) };
            if g == n {
                let s = shared.expect("shared job without planes");
                let act = &acts[n * inter..n * inter + inter_sh];
                match s {
                    SharedExpert::F32(s) => {
                        for (i, slot) in slots.iter_mut().enumerate() {
                            let r = r0 + i;
                            *slot = crate::glm5_ref::dot_f32(act, &s.down[r * inter_sh..(r + 1) * inter_sh]);
                        }
                    }
                    SharedExpert::Raw(s) => {
                        let (db, dt) = s.down;
                        let drb = raw_row_bytes(dt, inter_sh).expect("shared down row");
                        for (i, slot) in slots.iter_mut().enumerate() {
                            let r = r0 + i;
                            *slot = dot_raw_row(dt, &db[r * drb..(r + 1) * drb], act);
                        }
                    }
                }
            } else {
                let (_, _, db) = experts[g];
                let act = &acts[g * inter..(g + 1) * inter];
                for (i, slot) in slots.iter_mut().enumerate() {
                    let r = r0 + i;
                    *slot = dot_q2k_f32(&db[r * dn_rb..(r + 1) * dn_rb], act);
                }
            }
            if prof {
                charge_moe_job(g == n, thread_cpu_ns().saturating_sub(c0));
            }
        });
    }

    let ye: Vec<Vec<f32>> = (0..n).map(|e| ys[e * hidden..(e + 1) * hidden].to_vec()).collect();
    let sh = shared.map(|_| ys[n * hidden..n * hidden + hidden].to_vec());
    (ye, sh)
}

// ============================ streaming forward ===========================
// Same math as glm5_ref but pulling each tensor lazily from the mmap. Single
// sequence prefill over `tokens`; returns logits for the LAST position (decode)
// or all positions if `all_logits`. KV-less recompute prefill (correctness path).

/// Returns logits for the final token position `[vocab]`.
pub fn forward_last_logits(
    tokens: &[usize],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    verbose: bool,
) -> Result<Vec<f32>> {
    let seq = tokens.len();
    let hidden = cfg.hidden_size;
    let vocab = cfg.vocab_size;

    // causal mask t<=s
    let mut causal = vec![false; seq * seq];
    for s in 0..seq {
        for t in 0..=s {
            causal[s * seq + t] = true;
        }
    }

    // embed (gather rows; dequant the whole embedding once — it's promoted to
    // a low-bit-but-not-IQ1 type and is vocab*hidden, large but one-shot).
    let embed = g.dequant_name(&gguf_name(0, "embed"))?;
    let mut h = vec![0.0f32; seq * hidden];
    for (s, &tok) in tokens.iter().enumerate() {
        let src = tok * hidden;
        h[s * hidden..s * hidden + hidden].copy_from_slice(&embed[src..src + hidden]);
    }
    drop(embed);

    // The GGUF block_count (79) includes the trailing MTP/nextn layer (blk.78),
    // which llama.cpp marks "unused" and the MAIN forward must NOT run — it is a
    // separate speculative-decode head. Detect it by its `nextn.eh_proj` tensor
    // and stop before it (run only the real transformer layers, 0..78).
    let n_transformer = (0..cfg.num_hidden_layers)
        .take_while(|&l| !g.contains(&format!("blk.{l}.nextn.eh_proj.weight")))
        .count();
    let mut prev_topk: Option<Vec<Vec<usize>>> = None;
    for layer in 0..n_transformer {
        if verbose {
            eprintln!("  [stream] layer {layer}/{n_transformer}");
        }
        let w_in = g.dequant_name(&gguf_name(layer, "input_layernorm"))?;
        let xin = rms_norm(&h, seq, hidden, &w_in, cfg.rms_norm_eps);
        drop(w_in);

        // Dispatch, THREE WAYS: MLA+DSA layers have `attn_q_a.weight`, standard MHA layers have
        // `attn_q.weight`, and a LINEAR-attention block matches neither.
        //
        // ROUND 485: the linear arm was a REFUSAL here until now, which is why a prompt longer
        // than one token could not be run for GLM-5.3-Flash (34 of its 46 blocks) or Kimi K3 (69
        // of 93). `kda_stream` runs the whole prefix with a FRESH state, which is correct for
        // this function's recompute-everything caller and a trap for any other -- see its doc.
        let is_mla = g.contains(&format!("blk.{layer}.attn_q_a.weight"));
        let has_suffix = |suffix: &str| g.contains(&format!("blk.{layer}.{suffix}"));
        let is_kda = !is_mla && names_say_linear_attention(&has_suffix);
        let (attn_out, topk): (Vec<f32>, Option<Vec<Vec<usize>>>) = if is_kda {
            // THE RAW STREAM, not `xin`: `kda_n` applies this block's input norm itself.
            (kda_stream(&h, seq, cfg, g, layer)?, None)
        } else if is_mla {
            attention_stream(
                &xin,
                seq,
                cfg,
                g,
                layer,
                cfg.indexer_types[layer],
                prev_topk.as_ref(),
                &causal,
            )?
        } else {
            attention_stream_standard(&xin, seq, cfg, g, layer, &causal)?
        };
        if let Some(tk) = topk {
            prev_topk = Some(tk);
        }
        for i in 0..seq * hidden {
            h[i] += attn_out[i];
        }

        let w_pln = g.dequant_name(&gguf_name(layer, "post_attention_layernorm"))?;
        let pln = rms_norm(&h, seq, hidden, &w_pln, cfg.rms_norm_eps);
        drop(w_pln);

        let mlp_out = if layer < cfg.first_k_dense_replace {
            let gate = g.dequant_name(&gguf_name(layer, "ffn_gate"))?;
            let up = g.dequant_name(&gguf_name(layer, "ffn_up"))?;
            let down = g.dequant_name(&gguf_name(layer, "ffn_down"))?;
            swiglu_mlp(&pln, seq, hidden, cfg.intermediate_size, &gate, &up, &down)
        } else {
            moe_stream(&pln, seq, cfg, g, layer, None, None)?
        };
        for i in 0..seq * hidden {
            h[i] += mlp_out[i];
        }
    }

    // final norm + lm_head, only for the last position to save a vocab×hidden
    // matvec over every token.
    let w_fn = g.dequant_name(&gguf_name(0, "final_norm"))?;
    let last = &h[(seq - 1) * hidden..seq * hidden];
    let fnorm = rms_norm(last, 1, hidden, &w_fn, cfg.rms_norm_eps);
    drop(w_fn);
    let lm = g.dequant_name(&gguf_name(0, "lm_head"))?;
    let logits = linear(&fnorm, 1, hidden, &lm, vocab);
    Ok(logits)
}

/// Standard multi-head attention for GLM-5.3 layers that use `attn_q/k/v`
/// instead of MLA's `attn_q_a/q_b/kv_a_mqa/k_b/v_b`. Supports GQA when
/// n_kv_heads < n_heads (detected from the K tensor shape).
///
/// **No RoPE, and no linear recurrence.** This is correct only for a block that
/// genuinely is standard MHA. A linear-attention block reaching here produces
/// wrong tokens, which is what the recorded glm_5_3 E arm was doing; callers
/// must dispatch on `names_say_linear_attention` first. The doc comment here used to
/// say the wrong output was acceptable because "both E arms are identical" --
/// they are not, the baseline is llama.cpp -- and because only throughput
/// mattered, which stopped being true in round 457.
/// ROUND 458, and why this test exists at all.
///
/// ROUND 458. The dispatch below had TWO arms for THREE cases: `is_mla =
/// contains("attn_q_a.weight")`, else "standard MHA". GLM-5.3's linear-attention
/// blocks are spelled `kda_q` and match NEITHER, so every one of them fell into
/// the standard arm, which then asked for `attn_q.weight` -- a KIMI spelling --
/// and the run died with `tensor not found: blk.0.attn_q.weight`. The classifier
/// in `glm53_plan::plan` has read all three spellings since it learned the Kimi
/// one; this dispatch never did.
///
/// The two arms carried a licence for the wrong answer: *"both E arms are
/// identical, so wrong output is fine -- only throughput matters for the PASS"*.
/// Both halves of that are wrong. The premise is false -- E's baseline arm is
/// llama.cpp, which does NOT skip the linear path or RoPE -- and the licence is
/// VOID as of round 457, when E gained a correctness term: a pair whose decoded
/// text disagrees cannot pass however fast it is. The nonsense in the recorded
/// glm_5_3 arm ("inc inc incrites rites bra Gothic") was this shortcut, not a bug.
///
/// Rounds 484-485 IMPLEMENTED both arms instead -- `kda_decode_step` for the
/// cached decode path, `kda_stream` for the cacheless whole-sequence forward --
/// so the refusal this test used to raise is gone and the test now SELECTS the
/// linear arm. The history is kept because the dispatch is still three-way by
/// NAME, which is the part that was wrong in round 458.
/// Does this block's TENSOR NAMING say linear attention?
///
/// Split out from `refuse_if_linear_attention` so it is testable without a
/// checkpoint: `ShardedGguf` can only be built by mmapping real shards, and the
/// defect was in this three-way name test, not in the I/O around it.
///
/// Mirrors `glm53_plan::plan`'s `Attn::Kda` test, including Kimi K3's `attn_q`
/// spelling -- a LINEAR block that looks like standard MHA and is told apart
/// only by the ABSENCE of MLA's `_a`. Kimi reached `attention_stream_standard`
/// and appeared to work, silently, without its SSM path; it is refused too.
///
/// A genuine standard-MHA block is therefore INDISTINGUISHABLE by name from a
/// Kimi linear block. That is a property of the checkpoints, not of this test:
/// if such a model appears, the schedule must come from metadata, not names.
fn names_say_linear_attention(has: &dyn Fn(&str) -> bool) -> bool {
    has("kda_q.weight") || (has("attn_q.weight") && !has("attn_q_a.weight"))
}


fn attention_stream_standard(
    x: &[f32],
    seq: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    causal: &[bool],
) -> Result<(Vec<f32>, Option<Vec<Vec<usize>>>)> {
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;

    // Detect head_dim and n_kv_heads from tensor shapes.
    let q_name = format!("blk.{layer}.attn_q.weight");
    let k_name = format!("blk.{layer}.attn_k.weight");
    let q_out_dim = g.dims_of(&q_name).map(|d| d[1] as usize).unwrap_or(hidden);
    let k_out_dim = g.dims_of(&k_name).map(|d| d[1] as usize).unwrap_or(hidden);
    let head_dim = q_out_dim / nh;
    let n_kv_heads = k_out_dim / head_dim;

    // Q, K, V projections.
    let w_q = g.dequant_name(&q_name)?;
    let q = linear(x, seq, hidden, &w_q, q_out_dim);
    drop(w_q);

    let w_k = g.dequant_name(&k_name)?;
    let k = linear(x, seq, hidden, &w_k, k_out_dim);
    drop(w_k);

    let v_name = format!("blk.{layer}.attn_v.weight");
    let v_out_dim = g.dims_of(&v_name).map(|d| d[1] as usize).unwrap_or(k_out_dim);
    let w_v = g.dequant_name(&v_name)?;
    let v = linear(x, seq, hidden, &w_v, v_out_dim);
    drop(w_v);

    let scale = (head_dim as f32).powf(-0.5);

    // Scaled dot-product attention with causal mask, per head.
    let mut attn_out = vec![0.0f32; seq * q_out_dim];
    for h in 0..nh {
        let kv_h = h * n_kv_heads / nh; // GQA repeat index

        // scores[s,t] = Q[s,h,:] · K[t,kv_h,:] * scale
        let mut scores = vec![0.0f32; seq * seq];
        for s in 0..seq {
            for t in 0..seq {
                if !causal[s * seq + t] {
                    scores[s * seq + t] = f32::NEG_INFINITY;
                    continue;
                }
                let mut dot = 0.0f32;
                let q_off = s * q_out_dim + h * head_dim;
                let k_off = t * k_out_dim + kv_h * head_dim;
                for d in 0..head_dim {
                    dot += q[q_off + d] * k[k_off + d];
                }
                scores[s * seq + t] = dot * scale;
            }
        }

        // Softmax each row.
        for s in 0..seq {
            let row = &mut scores[s * seq..(s + 1) * seq];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                *v = (*v - mx).exp();
                sum += *v;
            }
            if sum > 0.0 {
                for v in row.iter_mut() {
                    *v /= sum;
                }
            }
        }

        // Weighted sum of V.
        let v_head_dim = v_out_dim / n_kv_heads;
        for s in 0..seq {
            for d in 0..v_head_dim {
                let mut acc = 0.0f32;
                for t in 0..seq {
                    acc += scores[s * seq + t] * v[t * v_out_dim + kv_h * v_head_dim + d];
                }
                attn_out[s * q_out_dim + h * v_head_dim + d] = acc;
            }
        }
    }

    // O projection: [seq, nh*v_head_dim] -> [seq, hidden]
    let o_name = format!("blk.{layer}.attn_output.weight");
    let o_in_dim = g.dims_of(&o_name).map(|d| d[0] as usize).unwrap_or(q_out_dim);
    let w_o = g.dequant_name(&o_name)?;
    let result = linear(&attn_out, seq, o_in_dim, &w_o, hidden);
    drop(w_o);

    Ok((result, None))
}

fn attention_stream(
    x: &[f32],
    seq: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    layer_type: LayerType,
    prev_topk: Option<&Vec<Vec<usize>>>,
    causal: &[bool],
) -> Result<(Vec<f32>, Option<Vec<Vec<usize>>>)> {
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_nope = cfg.qk_nope_head_dim;
    let qk_rope = cfg.qk_rope_head_dim;
    let qhd = cfg.q_head_dim();
    let kv_lora = cfg.kv_lora_rank;
    let vhd = cfg.v_head_dim;
    let scale = (qhd as f32).powf(-0.5);
    let theta = cfg.rope_theta;
    let conv = cfg.rope_convention;

    let w_qa = g.dequant_name(&gguf_name(layer, "q_a_proj"))?;
    let qa = linear(x, seq, hidden, &w_qa, cfg.q_lora_rank);
    drop(w_qa);
    let w_qan = g.dequant_name(&gguf_name(layer, "q_a_layernorm"))?;
    let qr = rms_norm(&qa, seq, cfg.q_lora_rank, &w_qan, 1e-6);
    drop(w_qan);
    let w_qb = g.dequant_name(&gguf_name(layer, "q_b_proj"))?;
    let q = linear(&qr, seq, cfg.q_lora_rank, &w_qb, nh * qhd);
    drop(w_qb);

    let w_kva = g.dequant_name(&gguf_name(layer, "kv_a_proj_with_mqa"))?;
    let ckv = linear(x, seq, hidden, &w_kva, kv_lora + qk_rope);
    drop(w_kva);
    let mut comp = vec![0.0f32; seq * kv_lora];
    let mut k_pe = vec![0.0f32; seq * qk_rope];
    for s in 0..seq {
        let row = &ckv[s * (kv_lora + qk_rope)..(s + 1) * (kv_lora + qk_rope)];
        comp[s * kv_lora..s * kv_lora + kv_lora].copy_from_slice(&row[..kv_lora]);
        k_pe[s * qk_rope..s * qk_rope + qk_rope].copy_from_slice(&row[kv_lora..]);
    }
    let w_kvan = g.dequant_name(&gguf_name(layer, "kv_a_layernorm"))?;
    let kv_latent = rms_norm(&comp, seq, kv_lora, &w_kvan, 1e-6);
    drop(w_kvan);

    let mut q_nope = vec![0.0f32; seq * nh * qk_nope];
    let mut q_pe = vec![0.0f32; seq * nh * qk_rope];
    for s in 0..seq {
        for hh in 0..nh {
            let src = (s * nh + hh) * qhd;
            q_nope[(s * nh + hh) * qk_nope..(s * nh + hh) * qk_nope + qk_nope]
                .copy_from_slice(&q[src..src + qk_nope]);
            let pe = &mut q_pe[(s * nh + hh) * qk_rope..(s * nh + hh) * qk_rope + qk_rope];
            pe.copy_from_slice(&q[src + qk_nope..src + qhd]);
            rope_apply(pe, qk_rope, s, theta, conv);
        }
        rope_apply(
            &mut k_pe[s * qk_rope..s * qk_rope + qk_rope],
            qk_rope,
            s,
            theta,
            conv,
        );
    }

    let topk_used: Option<Vec<Vec<usize>>> = match layer_type {
        LayerType::Full => indexer_stream(x, &qr, seq, cfg, g, layer, causal)?,
        LayerType::Shared => prev_topk.cloned(),
    };

    let neg = f32::MIN;
    let mut pe_scores = vec![0.0f32; nh * seq * seq];
    for hh in 0..nh {
        for s in 0..seq {
            for t in 0..seq {
                let allowed = causal[s * seq + t]
                    && topk_used
                        .as_ref()
                        .map(|tk| tk[s].contains(&t))
                        .unwrap_or(true);
                if !allowed {
                    pe_scores[(hh * seq + s) * seq + t] = neg;
                    continue;
                }
                let qoff = (s * nh + hh) * qk_rope;
                let koff = t * qk_rope;
                let mut dot = 0.0f32;
                for d in 0..qk_rope {
                    dot += q_pe[qoff + d] * k_pe[koff + d];
                }
                pe_scores[(hh * seq + s) * seq + t] = scale * dot;
            }
        }
    }

    // absorbed K/V via attn_k_b / attn_v_b. GGUF stores these SPLIT (DS4 fuses);
    // k_b dims [qk_nope, kv_lora, nh], v_b dims [kv_lora? …]. We treat:
    //   k_abs[h,t,d] = sum_l kv_latent[t,l] * k_b[h,l,d]   (per-head [kv_lora,qk_nope])
    //   v_abs[h,t,d] = sum_l kv_latent[t,l] * v_b[h,d,l]   (per-head [vhd,kv_lora])
    let k_b = g.dequant_name(&gguf_name(layer, "k_b"))?;
    let v_b = g.dequant_name(&gguf_name(layer, "v_b"))?;

    // Absorbed K: k_abs[h,t,d] = Σ_l kv_latent[t,l] * k_b[d + l*nope + h*nope*lora].
    // Transpose k_b from GGUF [qk_nope, kv_lora, nh] to [nh*qk_nope, kv_lora]
    // so we can use linear() for a threaded, contiguous-access matvec.
    let mut k_bt = vec![0.0f32; nh * qk_nope * kv_lora];
    let kb_stride0 = qk_nope; // dims[0]
    let kb_stride1 = qk_nope * kv_lora; // dims[0]*dims[1]
    for h in 0..nh {
        for d in 0..qk_nope {
            let src_base = d + h * kb_stride1;
            let dst_base = (h * qk_nope + d) * kv_lora;
            for l in 0..kv_lora {
                k_bt[dst_base + l] = k_b[src_base + l * kb_stride0];
            }
        }
    }
    drop(k_b);
    // k_abs via threaded linear: output [seq, nh*qk_nope].
    let k_abs = linear(&kv_latent, seq, kv_lora, &k_bt, nh * qk_nope);
    drop(k_bt);

    // v_b GGUF dims [kv_lora, vhd, nh]: v_get(l,d,h) = l + d*kv_lora + h*kv_lora*vhd.
    // This is already [nh*vhd, kv_lora] row-major → use linear() directly.
    let v_abs = linear(&kv_latent, seq, kv_lora, &v_b, nh * vhd);
    drop(v_b);

    // k_abs and v_abs are now [seq, nh*dim] from linear().
    let mut out = vec![0.0f32; seq * nh * vhd];
    for hh in 0..nh {
        for s in 0..seq {
            let qoff = (s * nh + hh) * qk_nope;
            let mut logits = vec![0.0f32; seq];
            let mut maxl = f32::NEG_INFINITY;
            for t in 0..seq {
                let bias = pe_scores[(hh * seq + s) * seq + t];
                if bias == neg {
                    logits[t] = f32::NEG_INFINITY;
                    continue;
                }
                let koff = t * (nh * qk_nope) + hh * qk_nope;
                let mut dot = 0.0f32;
                for d in 0..qk_nope {
                    dot += q_nope[qoff + d] * k_abs[koff + d];
                }
                logits[t] = scale * dot + bias;
                if logits[t] > maxl {
                    maxl = logits[t];
                }
            }
            let mut denom = 0.0f32;
            for t in 0..seq {
                if logits[t] == f32::NEG_INFINITY {
                    logits[t] = 0.0;
                } else {
                    logits[t] = (logits[t] - maxl).exp();
                    denom += logits[t];
                }
            }
            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
            let ob = (s * nh + hh) * vhd;
            for t in 0..seq {
                let p = logits[t] * inv;
                if p == 0.0 {
                    continue;
                }
                let vb = t * (nh * vhd) + hh * vhd;
                for d in 0..vhd {
                    out[ob + d] += p * v_abs[vb + d];
                }
            }
        }
    }

    let w_o = g.dequant_name(&gguf_name(layer, "o_proj"))?;
    let attn_out = linear(&out, seq, nh * vhd, &w_o, hidden);
    Ok((attn_out, topk_used))
}

/// Build a closure mapping logical (i,j,k) into a row-major 3-D tensor with the
fn indexer_stream(
    x: &[f32],
    qr: &[f32],
    seq: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    causal: &[bool],
) -> Result<Option<Vec<Vec<usize>>>> {
    if cfg.index_topk == 0 || cfg.index_n_heads == 0 || seq <= cfg.index_topk {
        return Ok(None);
    }
    let n_heads = cfg.index_n_heads;
    let hd = cfg.index_head_dim;
    let hidden = cfg.hidden_size;
    let theta = cfg.rope_theta;
    let conv = cfg.rope_convention;

    let wqb = g.dequant_name(&gguf_name(layer, "indexer_wq_b"))?;
    let mut q = linear(qr, seq, cfg.q_lora_rank, &wqb, n_heads * hd);
    drop(wqb);
    let wk = g.dequant_name(&gguf_name(layer, "indexer_wk"))?;
    let k_lin = linear(x, seq, hidden, &wk, hd);
    drop(wk);
    let knw = g.dequant_name(&gguf_name(layer, "indexer_k_norm_w"))?;
    let knb = g.dequant_name(&gguf_name(layer, "indexer_k_norm_b"))?;
    let mut k = layer_norm(&k_lin, seq, hd, &knw, &knb, 1e-5);
    drop(knw);
    drop(knb);

    let wp = g.dequant_name(&gguf_name(layer, "indexer_weights_proj"))?;
    let mut weights = linear(x, seq, hidden, &wp, n_heads);
    drop(wp);
    let wscale = (n_heads as f32).powf(-0.5) * (hd as f32).powf(-0.5);
    for v in weights.iter_mut() {
        *v *= wscale;
    }

    let rope_dim = cfg.qk_rope_head_dim.min(hd);
    for s in 0..seq {
        for hh in 0..n_heads {
            let base = (s * n_heads + hh) * hd;
            rope_apply(&mut q[base..base + hd], rope_dim, s, theta, conv);
        }
        rope_apply(&mut k[s * hd..s * hd + hd], rope_dim, s, theta, conv);
    }

    let mut out = Vec::with_capacity(seq);
    for s in 0..seq {
        let mut row = vec![f32::NEG_INFINITY; seq];
        for t in 0..seq {
            if !causal[s * seq + t] {
                continue;
            }
            let mut acc = 0.0f32;
            for hh in 0..n_heads {
                let qoff = (s * n_heads + hh) * hd;
                let koff = t * hd;
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += q[qoff + d] * k[koff + d];
                }
                acc += dot.max(0.0) * weights[s * n_heads + hh];
            }
            row[t] = acc;
        }
        let mut idx: Vec<usize> = (0..seq).collect();
        idx.sort_by(|&a, &b| {
            row[b]
                .partial_cmp(&row[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        idx.truncate(cfg.index_topk);
        out.push(idx);
    }
    Ok(Some(out))
}

/// Router logits: one dot of `xs` against each of `n_exp` rows of `gate_w`.
///
/// Each expert's sum is the same sequential f32 sum the serial loop computed -- bit-identical --
/// and only the loop over experts goes to the persistent pool. Round 342 measured the serial
/// loop at 11.6 ms per MoE layer, larger than the entire expert/shared wave: 288 dependent 4 KB
/// sums stream 4.7 MB from DRAM one lane at a time.
fn router_logits(gate_w: &[f32], xs: &[f32], n_exp: usize) -> Vec<f32> {
    let hidden = xs.len();
    let mut gates = vec![0.0f32; n_exp];
    if n_exp >= 16 && crate::pool::width() > 1 {
        let view = crate::pool::DisjointMut::new(gates.as_mut_slice());
        crate::pool::par_for(n_exp, &|e| {
            let we = &gate_w[e * hidden..(e + 1) * hidden];
            let d: f32 = xs.iter().zip(we).map(|(a, b)| a * b).sum();
            // SAFETY: job e owns slot e and distinct e give distinct slots.
            let slot = unsafe { view.range(e, e + 1) };
            slot[0] = d;
        });
    } else {
        for e in 0..n_exp {
            let we = &gate_w[e * hidden..(e + 1) * hidden];
            gates[e] = xs.iter().zip(we).map(|(a, b)| a * b).sum();
        }
    }
    gates
}

fn moe_stream(
    x: &[f32],
    seq: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    cache: Option<&Glm5KvCache>,
    dispatch: Option<&dyn KernelDispatcher>,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let n_exp = cfg.n_routed_experts;
    let latent = cfg.expert_latent_dim;
    // Round 342: the decode profiler showed the MLP as the largest term but only the expert
    // waves were timed inside it; these split the rest (router, raw-slice lookup, fold).
    let prof_moe = glm_prof_on() && layer == cfg.first_k_dense_replace;
    let t_route0 = std::time::Instant::now();

    // Router weights: use cache if available, else dequant.
    let gate_w_owned;
    let gate_w: &[f32] = if let Some(c) = cache {
        c.attn_weight(&gguf_name(layer, "moe_router"))
    } else {
        gate_w_owned = g.dequant_name(&gguf_name(layer, "moe_router"))?;
        &gate_w_owned
    };
    let e_bias_owned;
    let e_bias: &[f32] = if let Some(c) = cache {
        c.attn_weight(&gguf_name(layer, "moe_router_bias"))
    } else {
        e_bias_owned = g.dequant_name(&gguf_name(layer, "moe_router_bias"))?;
        &e_bias_owned
    };

    // route every token, collect the union of selected experts so each expert
    // is dequantized at most ONCE per layer.
    let mut inds_per_tok = Vec::with_capacity(seq);
    let mut scores_per_tok = Vec::with_capacity(seq);
    let mut needed: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    for s in 0..seq {
        let xs = &x[s * hidden..s * hidden + hidden];
        let gates = router_logits(gate_w, xs, n_exp);
        let (inds, scores) = group_expert_select(
            &gates,
            &e_bias,
            cfg.num_experts_per_tok,
            cfg.n_group,
            cfg.topk_group,
            cfg.routed_scaling_factor,
            cfg.norm_topk_prob,
        );
        for &e in &inds {
            needed.insert(e);
        }
        inds_per_tok.push(inds);
        scores_per_tok.push(scores);
    }
    let mut out = vec![0.0f32; seq * hidden];
    let route_ns = t_route0.elapsed().as_nanos();
    // ROUND 428: feed the stage timers that already existed into the aggregator, so one
    // DS4_TIME_OPS=1 run yields the MoE sub-stages in the same table as the q2k projection
    // instead of a per-layer stderr line that has to be summed by hand over every layer.
    // `record` does NOT gate itself -- it locks the aggregator on every call -- so the
    // `enabled()` guard is load-bearing in this hot path, not decoration.
    // `wave_ns` is deliberately NOT recorded: the round-427 op_time! wrapper sits INSIDE the
    // wave window, and recording both would double-count and could drive the
    // `_uninstrumented` residual negative. The wave's non-q2k part stays in that residual,
    // which is the honest place for work no timer claims.
    if crate::op_timer::enabled() {
        crate::op_timer::record("glm_moe_router", route_ns);
    }

    // K3 latent-MoE: project hidden → latent, run experts in latent space,
    // norm, project latent → hidden. GLM/DS4 (latent==0): experts use hidden
    // directly.
    if latent > 0 {
        // Project input to latent: x @ routed_up → [seq, latent]
        let routed_up_name = format!("blk.{layer}.ffn_routed_up.weight");
        let w_up = g.dequant_name(&routed_up_name)?;
        let x_lat = linear(x, seq, hidden, &w_up, latent);
        drop(w_up);

        // Accumulate expert outputs in latent space.
        //
        // The IQ1_S device arm: the experts' RAW 50-byte blocks go to the NPU, the batched
        // gate/up launch runs once per token, SiTU is folded on the host, and the batched down
        // launch returns each expert's latent output. The CPU fallback dequantises each expert
        // to three f32 planes first -- which is what made the first end-to-end run cost 11 min
        // per prompt token for K3's 896-expert tables.
        let mut lat_out = vec![0.0f32; seq * latent];
        let gate_name = gguf_name(layer, "moe_gate_exps");
        let up_name = gguf_name(layer, "moe_up_exps");
        let down_name = gguf_name(layer, "moe_down_exps");
        let mut dev_done = vec![false; seq];
        let t_mlp_in = std::time::Instant::now();
        if let Some(d) = dispatch.filter(|d| d.supports_iq1s()) {
            let mut planes: Vec<(&[u8], &[u8], &[u8])> = Vec::with_capacity(needed.len());
            let mut all_iq1s = true;
            for &e in &needed {
                let (gb, gt, _) = g.raw_expert(&gate_name, e, n_exp)?;
                let (ub, ut, _) = g.raw_expert(&up_name, e, n_exp)?;
                let (db, dt, _) = g.raw_expert(&down_name, e, n_exp)?;
                all_iq1s &= gt == GgmlType::IQ1_S && ut == GgmlType::IQ1_S && dt == GgmlType::IQ1_S;
                planes.push((gb, ub, db));
            }
            if all_iq1s {
                for s in 0..seq {
                    let xs = &x_lat[s * latent..s * latent + latent];
                    if let Some(ys) = d.expert_ffn_iq1s(layer, &planes, xs, latent, inter) {
                        for (idx, &e) in needed.iter().enumerate() {
                            if let Some(k) = inds_per_tok[s].iter().position(|&x| x == e) {
                                let sc = scores_per_tok[s][k];
                                for i in 0..latent {
                                    lat_out[s * latent + i] += sc * ys[idx][i];
                                }
                            }
                        }
                        dev_done[s] = true;
                    }
                }
            }
        }
        for &e in &needed {
            if dev_done.iter().all(|&d| d) {
                break;
            }
            let gate = g.dequant_expert(&gate_name, e, n_exp)?;
            let up = g.dequant_expert(&up_name, e, n_exp)?;
            let down = g.dequant_expert(&down_name, e, n_exp)?;
            for s in 0..seq {
                if dev_done[s] {
                    continue;
                }
                if let Some(k) = inds_per_tok[s].iter().position(|&x| x == e) {
                    let xs = &x_lat[s * latent..s * latent + latent];
                    let gv = linear(xs, 1, latent, &gate, inter);
                    let uv = linear(xs, 1, latent, &up, inter);
                    let act: Vec<f32> = gv
                        .iter()
                        .zip(uv.iter())
                        .map(|(&g, &u)| crate::glm5_ref::situ(g, u))
                        .collect();
                    let ye = linear(&act, 1, inter, &down, latent);
                    let sc = scores_per_tok[s][k];
                    for i in 0..latent {
                        lat_out[s * latent + i] += sc * ye[i];
                    }
                }
            }
        }

        let dev_ms = t_mlp_in.elapsed().as_secs_f64() * 1e3;
        let t_post = std::time::Instant::now();
        // Norm in latent space, then project back to hidden.
        let norm_name = format!("blk.{layer}.ffn_routed_norm.weight");
        let w_norm = g.dequant_name(&norm_name)?;
        let normed = rms_norm(&lat_out, seq, latent, &w_norm, cfg.rms_norm_eps);
        drop(w_norm);

        let routed_down_name = format!("blk.{layer}.ffn_routed_down.weight");
        let w_down = g.dequant_name(&routed_down_name)?;
        let proj = linear(&normed, seq, latent, &w_down, hidden);
        drop(w_down);

        for i in 0..seq * hidden {
            out[i] += proj[i];
        }
        if std::env::var_os("DS4_GLM_PROF").is_some() {
            eprintln!(
                "[mlp-in] layer {layer} dev={dev_ms:.1}ms post={:.1}ms",
                t_post.elapsed().as_secs_f64() * 1e3
            );
        }
    } else if seq == 1 && needed.len() > 1 {
        // Single-token decode: run Q2K experts and shared expert in parallel.
        // They write to independent buffers merged afterwards. On 192-core
        // Kunpeng 920, the Q2K path is mmap-page-fault-bound while the shared
        // expert is DRAM-bandwidth-bound, so they barely contend.
        let moe_prof = prof_moe;
        let t_moe = std::time::Instant::now();
        let needed_vec: Vec<usize> = needed.iter().copied().collect();
        let n_experts = needed_vec.len();
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        let thr_per_expert = (cores / n_experts).max(1).min(6);
        let gate_name = gguf_name(layer, "moe_gate_exps");
        let up_name = gguf_name(layer, "moe_up_exps");
        let down_name = gguf_name(layer, "moe_down_exps");
        let inter_sh = cfg.moe_intermediate_size * cfg.n_shared_experts.max(0);
        if moe_prof { eprintln!("  [moe L{layer}] router={:.2}ms n_exp={n_experts} experts={:?}", t_moe.elapsed().as_secs_f64()*1e3, &needed_vec); }
        let t_scope = std::time::Instant::now();
        let sh_ns = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let q2k_max_ns = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        // Round 336: one layer's Q2_K experts as two pool submissions. `None` (the paired
        // control, or a non-Q2_K expert tensor) keeps the per-expert scope path below.
        let t_raw = std::time::Instant::now();
        let raws: Option<Vec<(&[u8], &[u8], &[u8])>> = if glm_mlp_batch_on() {
            let mut v = Vec::with_capacity(n_experts);
            let mut all_q2k = true;
            for &e in &needed_vec {
                let (gb, gt, _) = g.raw_expert(&gate_name, e, n_exp)?;
                let (ub, ut, _) = g.raw_expert(&up_name, e, n_exp)?;
                let (db, dt, _) = g.raw_expert(&down_name, e, n_exp)?;
                all_q2k &= gt == GgmlType::Q2_K && ut == GgmlType::Q2_K && dt == GgmlType::Q2_K;
                v.push((gb, ub, db));
            }
            all_q2k.then_some(v)
        } else {
            None
        };
        // The shared expert's planes, raw first: the checkpoint carries them as Q8_0 (like the
        // attention tensors), so reading the blocks every step avoids the ~100 MB/layer f32
        // dequant that used to be most of the prefill warm-up. f32 planes remain the fallback
        // (paired control, or a checkpoint whose shared expert is not a raw-readable type).
        let shared_planes: Option<SharedExpert> = if glm_mlp_batch_on() && cfg.n_shared_experts > 0 {
            let sgn = gguf_name(layer, "moe_gate_shexp");
            let sun = gguf_name(layer, "moe_up_shexp");
            let sdn = gguf_name(layer, "moe_down_shexp");
            let raw = if raw_attn_eligible(g, &sgn, inter_sh, hidden)
                && raw_attn_eligible(g, &sun, inter_sh, hidden)
                && raw_attn_eligible(g, &sdn, hidden, inter_sh)
            {
                match (
                    g.raw_handle(&sgn),
                    g.raw_handle(&sun),
                    g.raw_handle(&sdn),
                ) {
                    (Ok((gb, gt, _)), Ok((ub, ut, _)), Ok((db, dt, _))) => Some(RawShared {
                        gate: (gb, gt),
                        up: (ub, ut),
                        down: (db, dt),
                        inter: inter_sh,
                    }),
                    _ => None,
                }
            } else {
                None
            };
            match raw {
                Some(r) => Some(SharedExpert::Raw(r)),
                None => cache.map(|c| {
                    SharedExpert::F32(SharedF32 {
                        gate: c.attn_weight(&sgn),
                        up: c.attn_weight(&sun),
                        down: c.attn_weight(&sdn),
                        inter: inter_sh,
                    })
                }),
            }
        } else {
            None
        };
        // ROUND 518: WHICH PATH THE SHARED EXPERT ACTUALLY TAKES, printed rather than assumed.
        // There are three -- `Raw` with a ggml type, `F32` out of the attention cache, or no
        // shared planes at all -- and the campaign has carried an UNVERIFIED note that this
        // checkpoint keeps them as Q8_0. The difference is 8.5 bits per weight against 32, so it
        // decides whether a cost found in the shared expert is bandwidth or arithmetic. One line,
        // on the one profiled layer, because the answer is a property of the checkpoint and does
        // not vary per token.
        if moe_prof {
            let kind = match &shared_planes {
                Some(SharedExpert::Raw(r)) => format!("Raw({:?},{:?},{:?})", r.gate.1, r.up.1, r.down.1),
                Some(SharedExpert::F32(_)) => "F32".to_string(),
                None => "none".to_string(),
            };
            eprintln!("  [moe L{layer}] shared_planes={kind} inter_sh={inter_sh} n_shared={}", cfg.n_shared_experts);
        }
        let raw_ns = t_raw.elapsed().as_nanos();
        if crate::op_timer::enabled() {
            crate::op_timer::record("glm_moe_raw_planes", raw_ns);
        }
        let t_wave = std::time::Instant::now();
        let (expert_outputs, sh_out): (Vec<Result<(usize, Vec<f32>)>>, Option<Vec<f32>>) =
            match (&raws, shared_planes) {
                // NATIVE Q2_K on the device (round 354): layer L's experts run on the chip that
                // holds its planes, reading the GGUF's own 84-byte blocks -- no dequant to f32 and
                // no host-side dot. The shared expert stays on the CPU two-wave path.
                (Some(raws), sp) if dispatch.map_or(false, |d| d.supports_q2k(layer)) => {
                    let d = dispatch.expect("arm guard checked dispatch");
                    // `raws` is positionally aligned with `needed_vec` (the two-wave path zips
                    // them), NOT indexed by expert id.
                    let planes: Vec<(&[u8], &[u8], &[u8])> =
                        raws.iter().take(needed_vec.len()).copied().collect();
                    // ROUND 427: this call carries the WHOLE batched Q2_K projection for the
                    // layer -- three chained launches (gate+up -> fold -> down) and one stream
                    // sync -- and it was the only uninstrumented step of GLM's decode. The
                    // op_time! region named "expert_matvec_q2k" in engine_ascend's dispatcher
                    // wraps the PER-EXPERT arm that this batched path replaced, so a
                    // DS4_TIME_OPS=1 run on this arm reported a share_pct table that did not
                    // contain the projections at all -- only the three CPU quant_row_* records
                    // below. A share read off that table would have been meaningless and
                    // plausible at the same time. Not nested: every other op_time! region lives
                    // in decode_step.rs, which is DS4's path, not GLM's.
                    let ye: Vec<Vec<f32>> = crate::op_time!("glm_expert_ffn_q2k_batched", {
                        d.expert_ffn_q2k(layer, &planes, x, hidden, inter)
                            .expect("supports_q2k implies expert_ffn_q2k")
                    });
                    let sh = sp.map(|sp| {
                        let (_, shared) = moe_q2k_two_waves(x, hidden, inter, &[], Some(sp));
                        shared.expect("shared expert output")
                    });
                    (
                        needed_vec.iter().copied().zip(ye).map(|(e, y)| Ok((e, y))).collect(),
                        sh,
                    )
                }
                // Round 337: experts and shared expert in the SAME two pool submissions, no
                // thread::scope at all.
                (Some(raws), Some(sp)) => {
                    let t0 = std::time::Instant::now();
                    let (ye, sh) = moe_q2k_two_waves(x, hidden, inter, raws, Some(sp));
                    q2k_max_ns.store(
                        t0.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    sh_ns.store(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    (
                        needed_vec.iter().copied().zip(ye).map(|(e, y)| Ok((e, y))).collect(),
                        sh,
                    )
                }
                _ => std::thread::scope(|s| {
                // Shared expert on a dedicated thread (runs f32 linear, ~8ms).
                let sh_handle = if cfg.n_shared_experts > 0 {
                    let sgn = gguf_name(layer, "moe_gate_shexp");
                    let sun = gguf_name(layer, "moe_up_shexp");
                    let sdn = gguf_name(layer, "moe_down_shexp");
                    let sh_ns2 = sh_ns.clone();
                    Some(s.spawn(move || -> Vec<f32> {
                        let t0 = std::time::Instant::now();
                        // ROUND 526: ablation arm, paired with DS4_MOE_SKIP_ROUTED.
                        if std::env::var("DS4_MOE_SKIP_SHARED").ok().as_deref() == Some("1") {
                            return vec![0.0f32; hidden];
                        }
                        // ROUND 527: split the shared expert into the three things it contributes
                        // per block -- an allocation of 3 x 100.7 MB of f32, the dequant arithmetic
                        // that fills them from 26.7 MB of mmapped Q8_0, and the 25.166 MMAC dot.
                        //
                        // Round 526 found that REMOVING this expert entirely makes the bucket 9x
                        // slower in wall with 80215 major faults a token, where the full arm has
                        // zero. The chain it offered -- the allocator retains arenas, so without
                        // this expert the routed path's 2.4 GB a block is returned to the kernel
                        // and reacquired -- was explicitly labelled inferred. These arms test it:
                        // `alloc` allocates and skips both the dequantisation and the dot;
                        // `alloc_deq` allocates and dequantises, then skips the dot.
                        let sh_mode = std::env::var("DS4_MOE_SHARED_MODE").unwrap_or_default();
                        if sh_mode == "alloc" || sh_mode == "alloc_deq" {
                            use std::sync::atomic::Ordering::Relaxed;
                            let n = inter_sh * hidden;
                            let planes: Vec<Vec<f32>> = if sh_mode == "alloc_deq" {
                                // Dequantise for real, so the mmapped Q8_0 bytes are read.
                                [&sgn, &sun, &sdn]
                                    .iter()
                                    .map(|nm| g.dequant_name(nm).expect("shared plane"))
                                    .collect()
                            } else {
                                (0..3).map(|_| vec![0.0f32; n]).collect()
                            };
                            SH_ALLOC.fetch_add(3, Relaxed);
                            // Keep the planes alive past the measurement point, so the allocation
                            // is held exactly as long as the real path holds it. `black_box` stops
                            // the optimiser from eliding an allocation whose values go unused.
                            std::hint::black_box(&planes);
                            let sh_ns_val = t0.elapsed().as_nanos() as u64;
                            sh_ns2.store(sh_ns_val, Relaxed);
                            SH_WALL_NS.fetch_add(sh_ns_val, Relaxed);
                            SH_JOBS.fetch_add(1, Relaxed);
                            return vec![0.0f32; hidden];
                        }
                        // ROUND 484: TWO PREDICATES FOR ONE DECISION, and they do not agree.
                        // The CACHE decision (the decode loop's `ensure_attn_cached_or_raw`)
                        // skips the f32 plane when `glm_attn_q2k_on()` holds and the tensor is
                        // raw-eligible. The READ decision above takes the raw path when
                        // `glm_mlp_batch_on()` holds and the handles resolve. This arm is the
                        // fallback for "raw not available", so on any input where the two
                        // disagree -- either flag flipped, or a raw handle that fails to resolve
                        // -- the plane was skipped and is then read. `attn_weight` panics on
                        // that, which is how a GLM decode step died at block 3 the first time
                        // the linear-attention blocks let one reach an MoE layer.
                        //
                        // `attn_weight_cow` is the existing answer for exactly this case: the
                        // cached plane when it is there, dequantised on the spot when it is not.
                        // The normal control path pays nothing, because there the plane IS cached.
                        // ROUND 529: serve the three planes from the memo when caching is on for
                        // this block. `shexp_plane_cached` returns None when it is off, so the
                        // uncached arm below is byte-for-byte the code it was before this round.
                        let memo_planes = match (
                            shexp_plane_cached(g, &sgn, layer),
                            shexp_plane_cached(g, &sun, layer),
                            shexp_plane_cached(g, &sdn, layer),
                        ) {
                            (Some(a), Some(b), Some(c)) => Some((a, b, c)),
                            _ => None,
                        };
                        if let Some((cg, cu, cd)) = memo_planes {
                            let r = crate::glm5_ref::swiglu_mlp_fused(x, hidden, inter_sh, &cg, &cu, &cd);
                            let sh_ns_val = t0.elapsed().as_nanos() as u64;
                            sh_ns2.store(sh_ns_val, std::sync::atomic::Ordering::Relaxed);
                            {
                                use std::sync::atomic::Ordering::Relaxed;
                                SH_WALL_NS.fetch_add(sh_ns_val, Relaxed);
                                SH_JOBS.fetch_add(1, Relaxed);
                            }
                            return r;
                        }
                        let (sg, su, sd) = match cache {
                            Some(c) => (
                                attn_weight_cow(c, g, &sgn),
                                attn_weight_cow(c, g, &sun),
                                attn_weight_cow(c, g, &sdn),
                            ),
                            None => (
                                std::borrow::Cow::Owned(
                                    g.dequant_name(&sgn).expect("shared expert gate"),
                                ),
                                std::borrow::Cow::Owned(
                                    g.dequant_name(&sun).expect("shared expert up"),
                                ),
                                std::borrow::Cow::Owned(
                                    g.dequant_name(&sdn).expect("shared expert down"),
                                ),
                            ),
                        };
                        let r = crate::glm5_ref::swiglu_mlp_fused(x, hidden, inter_sh, &sg, &su, &sd);
                        let sh_ns_val = t0.elapsed().as_nanos() as u64;
                        sh_ns2.store(sh_ns_val, std::sync::atomic::Ordering::Relaxed);
                        {
                            use std::sync::atomic::Ordering::Relaxed;
                            SH_WALL_NS.fetch_add(sh_ns_val, Relaxed);
                            SH_JOBS.fetch_add(1, Relaxed);
                        }
                        r
                    }))
                } else {
                    None
                };
                // Q2K routed experts: two pool submissions for the whole layer (round 336), or
                // the paired control's per-expert scope (8 threads, 6 sub-threads each).
                // DS4_MOE_DEQUANT forces the dequantise-then-f32 expert path even when all three
                // expert planes are Q2_K, defeating both direct-dot routes below. It exists to
                // ISOLATE the dequant path as a variable: the f64 reference driver dequantises
                // whole planes and accumulates in f64, while the direct dot works from Q2_K bytes
                // in f32, and round 499 could not say whether that difference is what makes the
                // two implementations' per-block states diverge. Diagnostic only -- it is strictly
                // more work per token (three full plane dequants per expert against a dot over the
                // same bytes), so it must never be the default.
                let force_dequant = std::env::var_os("DS4_MOE_DEQUANT").is_some();
                let eout: Vec<Result<(usize, Vec<f32>)>> = if let (Some(raws), false) = (raws.as_ref(), force_dequant) {
                    let t0 = std::time::Instant::now();
                    let (ye, _) = moe_q2k_two_waves(x, hidden, inter, raws, None);
                    q2k_max_ns.store(
                        t0.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    needed_vec.iter().copied().zip(ye).map(|(e, y)| Ok((e, y))).collect()
                } else {
                    let expert_handles: Vec<_> = needed_vec.iter().map(|&e| {
                        let gn = &gate_name;
                        let un = &up_name;
                        let dn = &down_name;
                        let q2k_ns2 = q2k_max_ns.clone();
                        s.spawn(move || -> Result<(usize, Vec<f32>)> {
                            let t0 = std::time::Instant::now();
                            // ROUND 526: ablation arm. The two MoE paths run CONCURRENTLY, so process CPU
                            // cannot be split between them, and a thread-CPU counter on this closure would
                            // miss the dequant and `linear` threads it spawns -- round 522's error exactly.
                            // Zeroing one path's output lets `moe_proc` attribute the other. The output is
                            // numerically wrong by construction; this is a cost measurement, not a decode.
                            if std::env::var("DS4_MOE_SKIP_ROUTED").ok().as_deref() == Some("1") {
                                return Ok((e, vec![0.0f32; hidden]));
                            }
                            let (gb, gt, _) = g.raw_expert(gn, e, n_exp)?;
                            let (ub, ut, _) = g.raw_expert(un, e, n_exp)?;
                            let (db, dt, _) = g.raw_expert(dn, e, n_exp)?;
                            let ye = if gt == GgmlType::Q2_K && ut == GgmlType::Q2_K && dt == GgmlType::Q2_K && !force_dequant {
                                swiglu_mlp_q2k(x, hidden, inter, gb, ub, db, thr_per_expert)
                            } else {
                                let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
                                let thr_per = (cores / 8).max(1);
                                // ROUND 523: phase split, wall-denominated. See MOE_FB_DEQ_NS.
                                let t_deq = std::time::Instant::now();
                                let gate = dequant_blocks_with_threads(gt, gb, inter * hidden, thr_per)?;
                                let up = dequant_blocks_with_threads(ut, ub, inter * hidden, thr_per)?;
                                let down = dequant_blocks_with_threads(dt, db, hidden * inter, thr_per)?;
                                let deq_ns = t_deq.elapsed().as_nanos() as u64;
                                let t_mlp = std::time::Instant::now();
                                let y = swiglu_mlp(x, 1, hidden, inter, &gate, &up, &down);
                                {
                                    use std::sync::atomic::Ordering::Relaxed;
                                    MOE_FB_DEQ_NS.fetch_add(deq_ns, Relaxed);
                                    MOE_FB_MLP_NS.fetch_add(t_mlp.elapsed().as_nanos() as u64, Relaxed);
                                    MOE_FB_JOBS.fetch_add(1, Relaxed);
                                }
                                y
                            };
                            let ns = t0.elapsed().as_nanos() as u64;
                            q2k_ns2.fetch_max(ns, std::sync::atomic::Ordering::Relaxed);
                            MOE_FB_EXPERT_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
                            Ok((e, ye))
                        })
                    }).collect();
                    expert_handles.into_iter()
                        .map(|h| h.join().expect("expert thread panicked")).collect()
                };
                let shout = sh_handle.map(|h| h.join().expect("shared expert panicked"));
                (eout, shout)
            }),
            };
        let wave_ns = t_wave.elapsed().as_nanos();
        let t_fold = std::time::Instant::now();
        for result in expert_outputs {
            let (e, ye) = result?;
            if let Some(k) = inds_per_tok[0].iter().position(|&idx| idx == e) {
                let sc = scores_per_tok[0][k];
                for i in 0..hidden { out[i] += sc * ye[i]; }
            }
        }
        if let Some(sh) = sh_out {
            for i in 0..hidden { out[i] += sh[i]; }
        }
        if moe_prof {
            let scope_ms = t_scope.elapsed().as_secs_f64() * 1e3;
            let shared_ms = sh_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
            let q2k_ms = q2k_max_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
            eprintln!("  [moe L{layer}] scope={scope_ms:.2}ms  shared={shared_ms:.2}ms  q2k_max={q2k_ms:.2}ms");
            let fold_ns = t_fold.elapsed().as_nanos();
            eprintln!(
                "  [moe L{layer}] route={:.2}ms raw={:.2}ms wave={:.2}ms fold={:.2}ms",
                route_ns as f64 / 1e6,
                raw_ns as f64 / 1e6,
                wave_ns as f64 / 1e6,
                fold_ns as f64 / 1e6
            );
        }
    } else {
        // Standard MoE, multi-token (generate_greedy): sequential.
        for &e in &needed {
            let gate = g.dequant_expert(&gguf_name(layer, "moe_gate_exps"), e, n_exp)?;
            let up = g.dequant_expert(&gguf_name(layer, "moe_up_exps"), e, n_exp)?;
            let down = g.dequant_expert(&gguf_name(layer, "moe_down_exps"), e, n_exp)?;
            for s in 0..seq {
                if let Some(k) = inds_per_tok[s].iter().position(|&x| x == e) {
                    let xs = &x[s * hidden..s * hidden + hidden];
                    let ye = swiglu_mlp(xs, 1, hidden, inter, &gate, &up, &down);
                    let sc = scores_per_tok[s][k];
                    for i in 0..hidden {
                        out[s * hidden + i] += sc * ye[i];
                    }
                }
            }
        }
    }

    // Shared expert for non-single-token paths (latent, multi-token).
    // Single-token decode runs the shared expert in parallel above.
    if cfg.n_shared_experts > 0 && !(seq == 1 && needed.len() > 1) {
        let inter_sh = cfg.moe_intermediate_size * cfg.n_shared_experts;
        let sgn = gguf_name(layer, "moe_gate_shexp");
        let sun = gguf_name(layer, "moe_up_shexp");
        let sdn = gguf_name(layer, "moe_down_shexp");
        let sg_owned; let su_owned; let sd_owned;
        let (sg, su, sd): (&[f32], &[f32], &[f32]) = if let Some(c) = cache {
            (c.attn_weight(&sgn), c.attn_weight(&sun), c.attn_weight(&sdn))
        } else {
            sg_owned = g.dequant_name(&sgn)?;
            su_owned = g.dequant_name(&sun)?;
            sd_owned = g.dequant_name(&sdn)?;
            (&sg_owned, &su_owned, &sd_owned)
        };
        let sh = swiglu_mlp(x, seq, hidden, inter_sh, sg, su, sd);
        for i in 0..seq * hidden {
            out[i] += sh[i];
        }
    }
    Ok(out)
}

/// Greedy generation: prefill `prompt`, then generate `n_new` tokens by
/// argmax, re-running a (recompute) prefill each step. Correctness path —
/// O(seq²) per step, but coherence is the goal, not speed.
pub fn generate_greedy(
    prompt: &[usize],
    n_new: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    verbose: bool,
) -> Result<Vec<usize>> {
    let mut tokens = prompt.to_vec();
    let mut generated = Vec::with_capacity(n_new);
    for step in 0..n_new {
        if verbose {
            eprintln!("[gen] step {step}/{n_new}, ctx={}", tokens.len());
        }
        let logits = forward_last_logits(&tokens, cfg, g, verbose)?;
        let next = argmax(&logits);
        tokens.push(next);
        generated.push(next);
    }
    Ok(generated)
}

pub fn argmax(v: &[f32]) -> usize {
    let mut bi = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    bi
}

// ============================ KV-cache decode =============================
//
// a TRUE token-by-token decode loop with a growing full-KV cache,
// replacing the O(seq²)-per-step recompute prefill (`generate_greedy`) for the
// generation path. GLM-5.2 is V3.2-style FULL-KV MLA (no sliding window, no
// compressor ring): the indexer selects top-`index_topk` over the ENTIRE KV
// history, so the cache must retain, for every past position and every layer:
//   * the compressed MLA latent `kv_latent[kv_lora]` (what k_b/v_b absorb), and
//   * the RoPE'd key positional part `k_pe[qk_rope]`, and
//   * the RoPE'd + normed indexer key `idx_k[index_head_dim]`
// so each new token can (a) run the indexer top-k over the full cached idx_k,
// (b) MLA-attend its q against the absorbed cached latent, with NO recompute of
// the past. The math is line-for-line `forward_last_logits`'s attention; only
// the storage differs (cache vs recompute), so the decoded argmax sequence is
// byte-identical to `generate_greedy` (validated in the engine + metal tests).

/// Per-layer growing full-KV cache. Row-major, one row appended per decode step.
#[derive(Clone, Default)]
pub struct LayerKv {
    /// `[n_pos, kv_lora]` compressed+normed MLA latent (k_b/v_b absorb against).
    pub kv_latent: Vec<f32>,
    /// `[n_pos, qk_rope]` RoPE'd shared key positional part.
    pub k_pe: Vec<f32>,
    /// `[n_pos, index_head_dim]` RoPE'd + layer-normed indexer key (full history).
    pub idx_k: Vec<f32>,
    /// Standard MHA K cache: `[n_pos, n_kv_heads * head_dim]`.
    pub std_k: Vec<f32>,
    /// Standard MHA V cache: `[n_pos, n_kv_heads * v_head_dim]`.
    pub std_v: Vec<f32>,
}

/// The full decode cache: one `LayerKv` per transformer layer, plus the number
/// of positions currently held.
pub struct Glm5KvCache {
    pub layers: Vec<LayerKv>,
    pub n_pos: usize,
    /// ROUND 484: the LINEAR-ATTENTION recurrence state, one per transformer block, created on
    /// that block's first decode step. A KDA block has no key/value cache at all -- its history
    /// lives in this fixed-size state (per-channel conv history plus a per-head memory matrix),
    /// which is why these models decode in constant memory where the MLA blocks grow with
    /// position. `None` means the block is not a KDA block, or has not been stepped yet.
    pub kda: Vec<Option<crate::kda_block::KdaState>>,
    /// Cached dequanted f32 attention weights (stable addresses for Q8 alias
    /// dispatch). Populated lazily on first decode step per layer when a
    /// KernelDispatcher is active.
    attn_f32: HashMap<String, Vec<f32>>,
    /// Q8_0 requantized bytes for each cached attention weight. Kept alive so
    /// the dispatcher's q8_alias table can reference them by raw pointer.
    attn_q8: HashMap<String, Vec<u8>>,
}

impl Glm5KvCache {
    pub fn new(n_transformer: usize) -> Self {
        Glm5KvCache {
            layers: vec![LayerKv::default(); n_transformer],
            n_pos: 0,
            // Built with a map rather than vec![None; n] so KdaState need not be Clone.
            kda: (0..n_transformer).map(|_| None).collect(),
            attn_f32: HashMap::new(),
            attn_q8: HashMap::new(),
        }
    }

    /// Ensure the f32 + Q8_0 cache for `name` is populated. On first call per
    /// name: dequant from GGUF, requantize to Q8_0 (when dispatch is active),
    /// and register the alias so the dispatcher routes through the NPU kernel.
    fn ensure_attn_cached(
        &mut self,
        name: &str,
        g: &ShardedGguf,
        dispatch: Option<&dyn KernelDispatcher>,
    ) -> Result<()> {
        if !self.attn_f32.contains_key(name) {
            // NUMA-distribute the f32 plane so CPU linear() reads hit local
            // memory across all 8 NUMA nodes (critical for o_proj at 268 MB).
            let f32_plane = crate::glm5_ref::numa_distribute_f32(g.dequant_name(name)?);
            if let Some(d) = dispatch {
                let q8 = crate::layer_view::quantize_q8_0(&f32_plane);
                // Insert FIRST so the heap-allocated Vec backing stores are
                // at their final addresses. register_q8_alias stores
                // (ptr, len) identity — must use the stored slices.
                self.attn_q8.insert(name.to_string(), q8);
                self.attn_f32.insert(name.to_string(), f32_plane);
                let stored_f32 = self.attn_f32.get(name).unwrap();
                let stored_q8 = self.attn_q8.get(name).unwrap();
                // SAFETY: both slices live in self.attn_f32 / attn_q8 which
                // outlive the dispatcher session. HashMap values are heap-
                // allocated and don't move on subsequent inserts.
                unsafe { d.register_q8_alias(stored_f32, stored_q8) };
            } else {
                self.attn_f32.insert(name.to_string(), f32_plane);
            }
        }
        Ok(())
    }

    /// Read a previously cached weight plane (panics if not populated).
    fn attn_weight(&self, name: &str) -> &[f32] {
        self.attn_f32.get(name).expect("attn weight not cached")
    }

    /// Cache this tensor as an f32 plane, or skip it when the raw-plane attention path will read
    /// the checkpoint's blocks directly every step.
    ///
    /// The skip is what removes the warm-up cost: the four attention tensors of GLM-5.3-Flash are
    /// 45 layers x 4 x (8192 x 4096 f32) = 24 GB of dequantised planes, and round 339's formal E
    /// wall was 185 s of which ~60 s was prefill/warm-up. Read paths that still need the f32 plane
    /// (the paired control, or a type with no raw reader) go through `attn_weight_cow`, which
    /// dequantises on demand.
    fn ensure_attn_cached_or_raw(
        &mut self,
        name: &str,
        g: &ShardedGguf,
        dispatch: Option<&dyn KernelDispatcher>,
        d_out: usize,
        d_in: usize,
    ) -> Result<()> {
        if !dispatch.map_or(false, |d| d.offloads_attn()) && glm_attn_q2k_on() && raw_attn_eligible(g, name, d_out, d_in) {
            return Ok(());
        }
        self.ensure_attn_cached(name, g, dispatch)
    }

}

/// Number of real transformer layers (stops before the trailing MTP/nextn head).
///
/// ROUND 496: PREFER THE DECLARED COUNT, keep the scan as a floor. GLM-5.3-Flash declares
/// `trunk_block_count = 45` against a `block_count` of 46, and the scan below independently finds
/// the same boundary by the MTP head's `nextn.eh_proj` tensor. Taking the MINIMUM of the two is
/// conservative in both directions: a checkpoint that declares no trunk count still stops at the
/// scanned head, and one whose head carries no `eh_proj` still stops at the declared count.
///
/// This function was already right. What was wrong was `examples/glm53_token.rs`, which sized the
/// cache from `num_hidden_layers` and so ran the MTP head as a 46th trunk block -- every
/// measurement this campaign took through that example, from round 484 on, carried one extra MLA
/// and MoE block in the residual stream. The serve path has used this function throughout.
pub fn n_transformer_layers(cfg: &DefaultsGlm5, g: &ShardedGguf) -> usize {
    let scanned = (0..cfg.num_hidden_layers)
        .take_while(|&l| !g.contains(&format!("blk.{l}.nextn.eh_proj.weight")))
        .count();
    cfg.trunk_blocks.min(scanned).min(cfg.num_hidden_layers).max(1)
}

/// One KV-cache decode step on the CPU: process token `tok` at absolute position
/// `cache.n_pos`, appending its KV to every layer's cache and returning the
/// next-token logits `[vocab]`. The attention math is identical to
/// `attention_stream`'s last-row computation, but K/V come from the cache (the
/// new token's KV is appended first, so the new row attends to itself + history).
/// Dispatch rms_norm through the NPU backend when available, CPU otherwise.
fn dispatch_rms_norm(
    x: &[f32],
    gamma: &[f32],
    eps: f32,
    dispatch: Option<&dyn KernelDispatcher>,
) -> Vec<f32> {
    match dispatch {
        Some(d) => d.rms_norm(x, gamma, eps),
        None => rms_norm(x, 1, x.len(), gamma, eps),
    }
}

/// Dispatch matvec through the NPU backend when available, CPU otherwise.
/// Single-vector only (rows=1).
fn dispatch_matvec(
    w: &[f32],
    x: &[f32],
    d_out: usize,
    dispatch: Option<&dyn KernelDispatcher>,
) -> Vec<f32> {
    match dispatch {
        Some(d) => d.matvec_f32(w, x, d_out),
        None => linear(x, 1, x.len(), w, d_out),
    }
}

/// Read the attention projections from the checkpoint's blocks instead of the cached f32 planes.
///
/// ON by default (round 339 decision): the raw plane is 3.76x fewer bytes off DRAM for Q8_0
/// attention and measured 1.14x decode on its own, plus 1.20x once the Q8_0 dot went NEON, with
/// the decoded text identical in every paired run. `DS4_GLM_ATTN_Q2K=0` restores the f32 planes
/// as the paired control; the raw arms are tolerance-equal to them, not bit-equal.
fn glm_attn_q2k_on() -> bool {
    static V: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("DS4_GLM_ATTN_Q2K").ok().as_deref() != Some("0")
    });
    *V
}

/// Run one layer's Q2_K experts as two pool submissions instead of a scope plus a barrier per
/// expert.
///
/// ON by default: the two paths are bit-identical (`batched_q2k_moe_matches_the_per_expert_mlp`,
/// and the decoded text is identical across 3 pairs), and the pool path measured 1.08x decode on
/// 910b (round 336). `DS4_GLM_MLP_BATCH=0` restores the per-expert scope as the paired control.
fn glm_mlp_batch_on() -> bool {
    static V: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("DS4_GLM_MLP_BATCH").ok().as_deref() != Some("0")
    });
    *V
}

/// Prefetch the next layers' attention planes into the page cache unless `DS4_GLM_PREFETCH=0`
/// (round 347; the syscall is cheap, the readahead is the kernel's).
fn glm_prefetch_on() -> bool {
    static V: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("DS4_GLM_PREFETCH").ok().as_deref() != Some("0")
    });
    *V
}

/// Q8_0 row dots through NEON unless `DS4_GLM_Q8_NEON=0` (the scalar paired control).
fn glm_q8_neon_on() -> bool {
    static V: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("DS4_GLM_Q8_NEON").ok().as_deref() != Some("0")
    });
    *V
}

/// Dot TWO Q8_0 rows per pass unless `DS4_GLM_Q8_ROWS2=0`; default OFF until measured.
///
/// ROUND 431. The attention matvec is the largest term in GLM's decode -- 290 ms of a 586 ms
/// token, round 350 -- and it streams about 18 GB/s where llama.cpp reaches about 51 GB/s over
/// the SAME bytes. Round 350 and round 352 between them eliminated the two obvious causes and
/// one more: the arithmetic (a ggml-style int8 maddubs/madd dot came back 6% SLOWER), the chunk
/// size (rows per job swept 8/32/64, 8 best) and the thread count (DS4_POOL_THREADS swept
/// 48/96/144/192 on 910b, 96 best, flat). What was never tested is the number of WEIGHT STREAMS
/// in flight per thread, and that is one: `matvec_q8_0_raw` walks a single row to completion
/// before touching the next, so each thread has exactly one sequential stream outstanding.
///
/// Dotting two rows per pass gives two independent streams per thread and, as a side effect,
/// reads `x` once per row PAIR instead of once per row. Default OFF so the device A/B is a
/// paired control in one build, the discipline that found the round-396 mask defect.
fn glm_q8_rows2_on() -> bool {
    static V: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var("DS4_GLM_Q8_ROWS2").ok().as_deref() == Some("1")
    });
    *V
}

/// Bytes of one row of `ty` for an input of `d_in` elements, when the raw reader covers that type.
fn raw_row_bytes(ty: GgmlType, d_in: usize) -> Option<usize> {
    match ty {
        GgmlType::Q8_0 if d_in > 0 && d_in % 32 == 0 => Some((d_in / 32) * 34),
        GgmlType::Q2_K if d_in > 0 && d_in % 256 == 0 => Some((d_in / 256) * 84),
        // ROUND 446: closes the last uncovered type in the GLM-5.3-Flash checkpoint.
        GgmlType::Q4_K if d_in > 0 && d_in % 256 == 0 => Some((d_in / 256) * 144),
        _ => None,
    }
}

/// Can the raw-plane attention path read this tensor with these dims?
fn raw_attn_eligible(g: &ShardedGguf, name: &str, d_out: usize, d_in: usize) -> bool {
    let Ok((bytes, ty, n)) = g.raw_handle(name) else {
        return false;
    };
    let Some(rb) = raw_row_bytes(ty, d_in) else {
        return false;
    };
    n == d_out * d_in && bytes.len() == d_out * rb
}

/// The attention weight plane for a projection that the raw path cannot serve: the cached f32
/// plane when present, else dequantise it on the spot (a mixed checkpoint, or the paired control).
fn attn_weight_cow<'a>(
    cache: &'a Glm5KvCache,
    g: &'a ShardedGguf,
    name: &str,
) -> std::borrow::Cow<'a, [f32]> {
    match cache.attn_f32.get(name) {
        Some(w) => {
            // ROUND 526: see `charge_shared_plane`. Borrowed means the f32 plane already exists.
            charge_shared_plane(true);
            std::borrow::Cow::Borrowed(&w[..])
        }
        None => {
            charge_shared_plane(false);
            std::borrow::Cow::Owned(g.dequant_name(name).unwrap_or_else(|e| {
                panic!("attention weight {name} not cached and not dequantisable: {e}")
            }))
        }
    }
}

/// Several raw planes against the same `x` in ONE pool submission. Each plan is
/// `(bytes, type, rows)`; the result is one `Vec` per plan, in order.
///
/// Attention's q/k/v share the activation, so submitting them separately pays the pool barrier
/// three times per layer for work that is one batch.
pub fn matvec_raw_multi(plans: &[(&[u8], GgmlType, usize)], x: &[f32]) -> Vec<Vec<f32>> {
    let mut offs = Vec::with_capacity(plans.len());
    let mut total = 0usize;
    for &(bytes, ty, rows) in plans {
        let rb = raw_row_bytes(ty, x.len()).expect("matvec_raw_multi: unsupported type");
        assert_eq!(bytes.len(), rows * rb, "matvec_raw_multi: {rows} rows of {} B", rb);
        offs.push((total, rb));
        total += rows;
    }
    let mut flat = vec![0.0f32; total];
    let chunk = 8usize;
    let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
    for (p, &(_, _, rows)) in plans.iter().enumerate() {
        let mut r = 0;
        while r < rows {
            let end = (r + chunk).min(rows);
            jobs.push((p, r, end));
            r = end;
        }
    }
    {
        let view = crate::pool::DisjointMut::new(flat.as_mut_slice());
        crate::pool::par_for(jobs.len(), &|j| {
            let (p, r0, r1) = jobs[j];
            let (bytes, ty, _) = plans[p];
            let (base, rb) = offs[p];
            // SAFETY: each job owns rows [r0, r1) of plan p's slice of `flat`.
            let slots = unsafe { view.range(base + r0, base + r1) };
            for (i, slot) in slots.iter_mut().enumerate() {
                let r = r0 + i;
                let row = &bytes[r * rb..(r + 1) * rb];
                *slot = match ty {
                    GgmlType::Q8_0 => dot_q8_0_any(row, x),
                    _ => dot_q2k_f32(row, x),
                };
            }
        });
    }
    let mut out = Vec::with_capacity(plans.len());
    let mut at = 0usize;
    for &(_, _, rows) in plans {
        out.push(flat[at..at + rows].to_vec());
        at += rows;
    }
    out
}

/// q, k and v in ONE pool submission when all three can be read raw, else per projection.
fn attn_qkv_matvecs(
    cache: &Glm5KvCache,
    g: &ShardedGguf,
    names: [&str; 3],
    x: &[f32],
    dims: [usize; 3],
    dispatch: Option<&dyn KernelDispatcher>,
) -> [Vec<f32>; 3] {
    if !dispatch.map_or(false, |d| d.offloads_attn()) && glm_attn_q2k_on() && !x.is_empty() {
        let mut plans = Vec::with_capacity(3);
        let mut ok = true;
        for (i, name) in names.iter().enumerate() {
            let plan = g.raw_handle(name).ok().and_then(|(bytes, ty, n)| {
                let rb = raw_row_bytes(ty, x.len())?;
                (n == dims[i] * x.len() && bytes.len() == dims[i] * rb)
                    .then_some((bytes, ty, dims[i]))
            });
            match plan {
                Some(p) => plans.push(p),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            let mut outs = matvec_raw_multi(&plans, x);
            let v = outs.pop().expect("three planes");
            let k = outs.pop().expect("three planes");
            let q = outs.pop().expect("three planes");
            return [q, k, v];
        }
    }
    [
        attn_matvec(cache, g, names[0], x, dims[0], dispatch),
        attn_matvec(cache, g, names[1], x, dims[1], dispatch),
        attn_matvec(cache, g, names[2], x, dims[2], dispatch),
    ]
}

/// One attention projection: the raw Q2_K plane when the paired control is on and the tensor is
/// Q2_K with matching dims, else the cached f32 plane exactly as before.
fn attn_matvec(
    cache: &Glm5KvCache,
    g: &ShardedGguf,
    name: &str,
    x: &[f32],
    d_out: usize,
    dispatch: Option<&dyn KernelDispatcher>,
) -> Vec<f32> {
    if !dispatch.map_or(false, |d| d.offloads_attn()) && glm_attn_q2k_on() && !x.is_empty() {
        if let Ok((bytes, ty, n)) = g.raw_handle(name) {
            if n == d_out * x.len() && x.len() % 32 == 0 && x.len() % 256 == 0 {
                let d_in = x.len();
                match ty {
                    GgmlType::Q2_K if bytes.len() == d_out * (d_in / 256) * 84 => {
                        return matvec_q2k_raw(bytes, x, d_out);
                    }
                    GgmlType::Q8_0 if bytes.len() == d_out * (d_in / 32) * 34 => {
                        return matvec_q8_0_raw(bytes, x, d_out);
                    }
                    // ROUND 446. Q4_K was the one type in this checkpoint with no in-place
                    // reader (round 443), so a Q4_K projection fell through to the f32 plane
                    // below at 7.11x the bytes. It serves kda_q/kda_k, which only the KDA
                    // port will read, so this arm is dormant until that lands.
                    GgmlType::Q4_K if bytes.len() == d_out * (d_in / 256) * 144 => {
                        return matvec_q4_k_raw(bytes, x, d_out);
                    }
                    _ => {}
                }
            }
        }
    }
    let w = attn_weight_cow(cache, g, name);
    dispatch_matvec(&w, x, d_out, dispatch)
}

/// Dispatched SwiGLU MLP for single-token (rows=1) decode steps.
fn dispatch_swiglu_mlp(
    x: &[f32],
    hidden: usize,
    inter: usize,
    gate_w: &[f32],
    up_w: &[f32],
    down_w: &[f32],
    dispatch: Option<&dyn KernelDispatcher>,
) -> Vec<f32> {
    let g = dispatch_matvec(gate_w, x, inter, dispatch);
    let u = dispatch_matvec(up_w, x, inter, dispatch);
    let mut act = vec![0.0f32; inter];
    for i in 0..inter {
        act[i] = crate::glm5_ref::silu(g[i]) * u[i];
    }
    dispatch_matvec(down_w, &act, hidden, dispatch)
}

pub fn decode_step(
    tok: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    cache: &mut Glm5KvCache,
    dispatch: Option<&dyn KernelDispatcher>,
) -> Result<Vec<f32>> {
    let hidden = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let pos = cache.n_pos; // 0-indexed absolute position of this token
    let prof = glm_prof_on();
    let mut t_rms_ns: u128 = 0;
    let mut t_attn_ns: u128 = 0;
    // ROUND 506: the attn bucket covers THREE different attention implementations and the
    // only `[attn-prof]` print in this file sits inside the standard-MHA body gated on
    // `layer == 0`, so it fired zero times across round 505's whole 32-token run -- GLM 5.3
    // spells 34 of its 46 blocks as KDA and the rest as MLA, and never takes that branch
    // (see the ROUND 458 note above the dispatch). Round 505 measured this bucket FLAT at
    // 4.923 s a token and co-dominant at 48-50% of a converged token, which makes it the
    // only remaining software lever, so it has to be attributable per branch before anyone
    // proposes a change to it. These three counters partition `t_attn_ns` exactly: every
    // arm of the dispatch adds to exactly one of them.
    let mut t_attn_kda_ns: u128 = 0;
    let mut t_attn_mla_ns: u128 = 0;
    // ROUND 510: the SAME partition on the thread-CPU clock. Separate counters rather than a
    // tuple so the wall arithmetic below is untouched and the two clocks cannot be confused.
    let mut c_attn_ns: u128 = 0;
    let mut c_attn_kda_ns: u128 = 0;
    let mut c_attn_mla_ns: u128 = 0;
    let mut c_attn_std_ns: u128 = 0;
    let mut c_attn_per_layer: Vec<u128> = Vec::new();
    // Layers where CPU exceeded wall, and BY HOW MUCH. Round 510 recorded only the count, and
    // so could not evaluate its own criterion -- which was "by more than clock granularity".
    // CLOCK_MONOTONIC measures at 1000 ns resolution against the thread clock's 42 ns, so a
    // sub-microsecond excess is expected quantisation and anything at or above 1000 ns is not.
    let mut cpu_over_wall: usize = 0;
    let mut cpu_over_wall_max_ns: u128 = 0;
    // ROUND 514: the PROCESS CPU clock on the attention bucket. Not a result -- the CONTROL
    // that licenses reading the same clock on the MLP bucket below.
    //
    // SPLIT BY BRANCH, because the bucket as a whole is the WRONG control and measuring it
    // taught me that. On the whole bucket the process clock reads 1090 ms against the thread
    // clock's 775 ms -- a 1.41 ratio, far outside the 15% the control asked for -- and the
    // per-branch lines say where it comes from: the MLA blocks run 59 ms of wall against
    // 24 ms of thread CPU, so MLA THREADS, and `c_attn_mla_ns` has been an undercount since
    // round 510 without the `cpu > wall` check ever being able to say so. KDA does not: 758 ms
    // of wall against 751 ms of thread CPU, a ratio of 0.99. So the honest control is the KDA
    // sub-bucket alone, and `p_attn_kda_ns` against `c_attn_kda_ns` is the comparison that
    // either licenses the MoE figure or refuses it.
    let mut p_attn_ns: u128 = 0;
    let mut p_attn_kda_ns: u128 = 0;
    let mut p_attn_mla_ns: u128 = 0;
    let mut p_attn_std_ns: u128 = 0;
    let mut t_attn_std_ns: u128 = 0;
    // ROUND 507: per-LAYER attention time, to settle what round 506's per-branch counters could
    // not see. Round 506 found the KDA branch owns 99.05% of the bucket at 138.6 ms averaged
    // over 34 blocks, and predicted the blocks were alike -- a claim its own instrumentation
    // could not test, so it was recorded inconclusive. Optimising the shared implementation is
    // right only if they ARE alike; if a few dominate, those are the target instead. Indexed by
    // layer, so `t_attn_per_layer[l]` pairs with `attn_branch_of[l]`.
    let mut t_attn_per_layer: Vec<u128> = Vec::new();
    let mut attn_branch_of: Vec<u8> = Vec::new();
    let mut t_mlp_ns: u128 = 0;
    // ROUND 514: the MLP bucket on both CPU clocks, and split dense/MoE.
    //
    // WHY THIS BUCKET NOW. Round 513 moved the KDA matvec 6.36x and the whole token only
    // 2.37x, and the `[decode-prof]` lines from that round say where the rest is: mlp 1540 ms
    // of a 2400 ms token (64%) against attn 790 ms (33%). MoE is the dominant half of the
    // decode step and was the only uninstrumented one.
    //
    // `c_mlp_ns` is the CALLER's own on-core time and `p_mlp_ns` is the whole process's. They
    // are kept separate because for this bucket they answer different questions: the MoE path
    // goes through `crate::pool::par_for`, so the caller's thread clock sees only the jobs the
    // submitter claimed itself, while the process clock sees the work. Their RATIO against
    // wall is the first direct read of this host's effective parallelism on MoE.
    let mut c_mlp_ns: u128 = 0;
    let mut p_mlp_ns: u128 = 0;
    // The dense/MoE partition, exactly as `t_attn_*` partitions attention: blocks below
    // `first_k_dense_replace` take the dense SwiGLU arm and every later block takes MoE. Both
    // counters are fed from one `t0`/one elapsed, so the partition cannot drift from the
    // dispatch that produced it.
    let mut t_mlp_moe_ns: u128 = 0;
    let mut t_mlp_dense_ns: u128 = 0;
    let mut p_mlp_moe_ns: u128 = 0;
    let mut p_mlp_dense_ns: u128 = 0;
    // The same one-sided premise check as attention, run here precisely because it CANNOT
    // fail in the direction this bucket is at risk of: a pool makes the caller's thread clock
    // an undercount, and `cpu > wall` only detects an overcount. Reporting a zero count is
    // reporting that the check is blind here, which is the finding.
    let mut mlp_cpu_over_wall: usize = 0;
    let mut t_mlp_per_layer: Vec<u128> = Vec::new();
    let mut p_mlp_per_layer: Vec<u128> = Vec::new();
    let mut c_mlp_per_layer: Vec<u128> = Vec::new();
    let step_t0 = std::time::Instant::now();

    // Embed: dequant only the single row for this token, not the entire table.
    let mut h = g.dequant_row(&gguf_name(0, "embed"), tok, vocab)?;
    // ROUND 496: the residual becomes `hc_count` PARALLEL STREAMS, all seeded from the embedding.
    // This is a per-forward-pass quantity, not cache state: it is the residual stream, not a KV
    // cache, so it is born here and dies at the head. `hc_count <= 1` leaves it empty and every
    // site below is a no-op, which is what every non-GLM-5.3 checkpoint wants.
    let hc_on = cfg.hc_count > 1;
    let mut hc_streams: Vec<Vec<f64>> = if hc_on {
        vec![h.iter().map(|v| *v as f64).collect(); cfg.hc_count]
    } else {
        Vec::new()
    };

    // ROUND 670: NAME-MATCHED TAPS FOR THE REFERENCE DUMP.
    //
    // `llama-eval-callback` prints a `sum` for every graph tensor it evaluates, named
    // `embd`, `hc_attn_post-N`, `ffn_out-N`, `l_out-N`. Those are the quantities a
    // bisect needs, and `DS4_GLM_BLOCK_RMS` prints a different one (the collapsed
    // residual rms), so the two dumps are not comparable as they stand. Gated on
    // `DS4_HC_TAPS`, one line per tensor per step, summed across steps by the caller.
    let hc_taps = std::env::var_os("DS4_HC_TAPS").is_some();
    if hc_taps {
        let s: f64 = h.iter().map(|v| *v as f64).sum();
        eprintln!("[tap] embd {s:.6}");
    }

    let n_transformer = cache.layers.len();
    let mut prev_topk: Option<Vec<usize>> = None;
    // ROUND 518: zero the per-job expert-wave accumulators so the figures printed below are THIS
    // token's, not cumulative. A normal run never calls this.
    if prof {
        moe_cpu_split_reset();
    }
    // ROUND 525: CREATE THE COLD CONDITION IN-PROCESS, as the paired control for round 523's
    // stall.
    //
    // Round 523 measured the summed fallback-expert wall at 3.4x to 12.3x the process CPU, and
    // round 524's fault counters read ZERO major faults in a run where that stall was absent --
    // in a BUSIER window, which eliminated contention as its cause and left page-in as the
    // supported but unproven candidate. Round 524 then recorded that proving it needed a
    // privileged `purge`, which was wrong: `advice_release_prefix` already does this, per tensor
    // prefix, in-process, and more precisely than evicting the whole 96.5 GB would.
    //
    // `DS4_RELEASE_BLK=1` drops the trunk's mapped pages before each token, so every token meets
    // a cold expert mapping instead of only token 0. It is a PAIRED CONTROL, not a feature: the
    // two arms have to be alternated in one window because this host's load moves by more than
    // most effects this campaign measures (round 516).
    //
    // What this creates is a cold MAPPING. A true cold start also has an empty buffer cache, and
    // whether those differ is exactly what the minflt-versus-majflt split now reports.
    if std::env::var("DS4_RELEASE_BLK").ok().as_deref() == Some("1") {
        let released = g.advice_release_prefix("blk.");
        if prof {
            eprintln!(
                "[release] pos={pos} advised={} MB (MADV_DONTNEED over blk.* before this token)",
                released / (1024 * 1024)
            );
        }
    }
    if prof {
        faults_mark();
        use std::sync::atomic::Ordering::Relaxed;
        SH_BORROWED.store(0, Relaxed);
        SH_OWNED.store(0, Relaxed);
        SH_WALL_NS.store(0, Relaxed);
        SH_JOBS.store(0, Relaxed);
        SH_ALLOC.store(0, Relaxed);
        SH_CACHED.store(0, Relaxed);
    }
    for layer in 0..n_transformer {
        // Round 347: overlap the next layers' attention-plane cold reads with this layer's
        // compute. The syscall queues kernel readahead; those planes are 6.4 GB of Q8_0 blocks
        // that otherwise fault in one layer at a time on the first token (8.5 s of the prefill).
        if glm_prefetch_on() {
            for ahead in 1..=2usize {
                let l = layer + ahead;
                if l < n_transformer {
                    // Standard-MHA layers name these blk.{l}.attn_{q,k,v}.weight /
                    // attn_output.weight; MLA layers have different names and the helper no-ops
                    // on a tensor it cannot find.
                    for role in ["attn_q", "attn_k", "attn_v", "attn_output"] {
                        g.prefetch_tensor(&format!("blk.{l}.{role}.weight"));
                    }
                }
            }
        }
        // Cache layernorm weights (tiny, dequanted every step otherwise).
        let iln_name = gguf_name(layer, "input_layernorm");
        let pln_name = gguf_name(layer, "post_attention_layernorm");
        cache.ensure_attn_cached(&iln_name, g, None)?;
        cache.ensure_attn_cached(&pln_name, g, None)?;

        // Cache dense-FFN or MoE router/shared-expert weights.
        if layer < cfg.first_k_dense_replace {
            let gn = gguf_name(layer, "ffn_gate");
            let un = gguf_name(layer, "ffn_up");
            let dn = gguf_name(layer, "ffn_down");
            cache.ensure_attn_cached(&gn, g, dispatch)?;
            cache.ensure_attn_cached(&un, g, dispatch)?;
            cache.ensure_attn_cached(&dn, g, dispatch)?;
        } else {
            let rn = gguf_name(layer, "moe_router");
            let rb = gguf_name(layer, "moe_router_bias");
            cache.ensure_attn_cached(&rn, g, None)?;
            cache.ensure_attn_cached(&rb, g, None)?;
            if cfg.n_shared_experts > 0 {
                let sgn = gguf_name(layer, "moe_gate_shexp");
                let sun = gguf_name(layer, "moe_up_shexp");
                let sdn = gguf_name(layer, "moe_down_shexp");
                let inter_sh = cfg.moe_intermediate_size * cfg.n_shared_experts.max(0);
                // ROUND 484: ONE ELIGIBILITY QUESTION, ASKED TWO WAYS -- the root cause of the
                // panic that stopped the first GLM decode step to reach an MoE layer.
                //
                // Both sites ask `raw_attn_eligible` of the same three tensors with the same
                // widths, and then COMBINE the answers differently: this one skipped the f32
                // plane PER TENSOR, while the reader takes the raw path only if ALL THREE are
                // eligible and otherwise reads an f32 plane for all three. Two of three eligible
                // therefore skipped two planes that were then read -- and `attn_weight` panics
                // rather than erroring, so it surfaced as a thread panic inside the MoE wave.
                //
                // Cache unless the reader will actually take the raw path. This costs nothing in
                // the normal case: all three eligible means the raw path serves them and no plane
                // is built, which is the warm-up saving round 339 measured.
                let all_raw = raw_attn_eligible(g, &sgn, inter_sh, hidden)
                    && raw_attn_eligible(g, &sun, inter_sh, hidden)
                    && raw_attn_eligible(g, &sdn, hidden, inter_sh);
                if all_raw {
                    cache.ensure_attn_cached_or_raw(&sgn, g, None, inter_sh, hidden)?;
                    cache.ensure_attn_cached_or_raw(&sun, g, None, inter_sh, hidden)?;
                    cache.ensure_attn_cached_or_raw(&sdn, g, None, hidden, inter_sh)?;
                } else {
                    cache.ensure_attn_cached(&sgn, g, None)?;
                    cache.ensure_attn_cached(&sun, g, None)?;
                    cache.ensure_attn_cached(&sdn, g, None)?;
                }
            }
        }

        // Cache indexer weights for MLA layers (dequant from mmap is expensive).
        //
        // ROUND 484: THREE ARMS FOR THREE CASES. Round 458 found this dispatch had two arms for
        // three, so every linear-attention block fell into the standard-MHA one and the run died
        // asking for a Kimi tensor name; it was then REFUSED rather than misrouted. It is now
        // IMPLEMENTED -- `kda_decode_step` carries the recurrence -- so the refusal is gone from
        // the decode path. The PREFILL path at the top of this file still refuses.
        let is_mla = g.contains(&format!("blk.{layer}.attn_q_a.weight"));
        let has_suffix = |suffix: &str| g.contains(&format!("blk.{layer}.{suffix}"));
        let is_kda = !is_mla && names_say_linear_attention(&has_suffix);
        if is_mla && cfg.index_topk > 0 && cfg.index_n_heads > 0 {
            cache.ensure_attn_cached(&gguf_name(layer, "indexer_wk"), g, None)?;
            cache.ensure_attn_cached(&gguf_name(layer, "indexer_k_norm_w"), g, None)?;
            cache.ensure_attn_cached(&gguf_name(layer, "indexer_k_norm_b"), g, None)?;
            cache.ensure_attn_cached(&gguf_name(layer, "indexer_wq_b"), g, None)?;
            cache.ensure_attn_cached(&gguf_name(layer, "indexer_weights_proj"), g, None)?;
        }

        // ROUND 496: MIX BEFORE THE SUBLAYER. `block_input` collapses the streams into the vector
        // this sublayer sees, and it REPLACES h -- the previous block's h is not an input here, the
        // streams are. The coefficients are predicted from the streams as they stand now, so this
        // must run before the norm below and not after it.
        let mut attn_hp = None;
        if hc_on {
            let hp = hc_params(
                cache,
                g,
                layer,
                ["hc_attn_fn", "hc_attn_base", "hc_attn_scale"],
                &hc_streams,
                cfg,
            )?;
            h = hp
                .block_input(&hc_streams, cfg.hc_count)
                .iter()
                .map(|v| *v as f32)
                .collect();
            attn_hp = Some(hp);
        }

        // ROUND 672: the block input after the HC pre-mix, before the KDA/MLA dispatch.
        // The reference names this `hc_attn_pre-N`; it splits the block-0 error between
        // the pre-mix and the KDA arithmetic.
        if hc_taps {
            let s: f64 = h.iter().map(|v| *v as f64).sum();
            eprintln!("[tap] hc_attn_pre-{layer} {s:.6}");
        }

        let t0 = std::time::Instant::now();
        let xin = dispatch_rms_norm(&h, cache.attn_weight(&iln_name), cfg.rms_norm_eps, dispatch);
        if prof { t_rms_ns += t0.elapsed().as_nanos(); }

        let t0 = std::time::Instant::now();
        // ROUND 510: read beside `t0` and closed beside its elapsed, so both clocks bracket
        // exactly the same statements. One `t0`, one `c0`, one dispatch -- the round-506 rule.
        let c0 = thread_cpu_ns();
        // ROUND 514: read AFTER the thread clock so the process interval carries the cost of
        // that read. That biases `p_attn_ns` UP against `c_attn_ns`, which makes the
        // agreement the control needs HARDER to show, never easier -- the round-511 rule
        // applied to a third clock.
        let p0 = proc_cpu_ns();
        // ROUND 506: `attn_branch` names which arm ran, so the elapsed time below lands in the
        // matching counter. Kept as a separate binding rather than timing inside each arm so the
        // partition cannot drift from the dispatch: there is one `t0`, one elapsed, one target.
        let attn_branch = if is_mla { 0u8 } else if is_kda { 1u8 } else { 2u8 };
        let (attn_out, topk) = if is_mla {
            attention_decode_step(
                &xin,
                pos,
                cfg,
                g,
                layer,
                cfg.indexer_types[layer],
                prev_topk.as_ref(),
                cache,
                dispatch,
            )?
        } else if is_kda {
            // THE RAW HIDDEN STATE, not `xin`: `kda_n` applies this block's input norm itself.
            // A KDA block returns no top-k -- the indexer belongs to the MLA blocks.
            (kda_decode_step(&h, cfg, g, layer, cache, dispatch)?, None)
        } else {
            attention_decode_step_standard(
                &xin,
                pos,
                cfg,
                g,
                layer,
                cache,
                dispatch,
            )?
        };
        if prof {
            // ROUND 511: the CPU clock is read FIRST on close. Round 510 read wall first, so the
            // CPU interval covered the cost of `t0.elapsed()` on top of the work and was biased
            // UPWARD against the very comparison it was being checked by -- a bias I introduced
            // into my own premise check. Reading CPU first biases the other way, which is the
            // safe direction: it can only make a violation harder to produce, never easier.
            let c = thread_cpu_ns().saturating_sub(c0);
            // ROUND 514: closed in the same order it was opened -- thread, process, wall --
            // so each clock's interval contains the reads of the ones before it and every
            // bias runs against the claim being made.
            let pcpu = proc_cpu_ns().saturating_sub(p0);
            let d = t0.elapsed().as_nanos();
            t_attn_ns += d;
            c_attn_ns += c;
            p_attn_ns += pcpu;
            match attn_branch {
                0 => p_attn_mla_ns += pcpu,
                1 => p_attn_kda_ns += pcpu,
                _ => p_attn_std_ns += pcpu,
            }
            match attn_branch {
                0 => t_attn_mla_ns += d,
                1 => t_attn_kda_ns += d,
                _ => t_attn_std_ns += d,
            }
            match attn_branch {
                0 => c_attn_mla_ns += c,
                1 => c_attn_kda_ns += c,
                _ => c_attn_std_ns += c,
            }
            c_attn_per_layer.push(c);
            // The premise check. CPU over wall for a single-threaded section is impossible, so
            // a hit means the path threads and the CPU figures are undercounts.
            if c > d {
                cpu_over_wall += 1;
                cpu_over_wall_max_ns = cpu_over_wall_max_ns.max(c - d);
            }
            // ROUND 507: the loop walks layers in order and visits each exactly once per token,
            // so pushing here keeps both vectors indexed by layer without carrying the index.
            t_attn_per_layer.push(d);
            attn_branch_of.push(attn_branch);
        }
        // ROUND 671: the pre-HC attention output, matching the reference's `kda_out-N`
        // (KDA blocks) / `attn_output-N` (MLA blocks). This is the point that splits the
        // block-0 error between the attention block and the hyper-connection post.
        if hc_taps {
            let s: f64 = attn_out.iter().map(|v| *v as f64).sum();
            eprintln!("[tap] attn_out-{layer} {s:.6}");
        }
        // ROUND 490: the ATTENTION OUTPUT's own rms, before the residual add, in the form the f64
        // driver prints it. Round 489 showed block 3 diverging 40% from that driver with every
        // other block inside 2%; this splits the block in half so the next question is about one
        // half rather than about the block.
        if std::env::var_os("DS4_GLM_BLOCK_RMS").is_some() {
            let ss: f64 = attn_out.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            // ROUND 490: the first three COMPONENTS too. Equal rms is not an equal vector, and the
            // block-3 numbers prove it matters: the two MoE halves agree to 2.8% in rms and yet the
            // post-block states differ by 40%, which only a DIRECTION difference can do.
            eprintln!(
                "[stream] block {layer}: attn rms {:.4} first {:?}",
                (ss / hidden as f64).sqrt(),
                &attn_out[..3.min(attn_out.len())]
            );
        }
        if let Some(tk) = topk {
            prev_topk = Some(tk);
        }
        for i in 0..hidden {
            h[i] += attn_out[i];
        }
        // ROUND 496: RECOMBINE WITH THE SUBLAYER OUTPUT, NOT THE POST-RESIDUAL STATE. `next_state`
        // computes `post[i]*block_out + sum_j comb[i][j]*state[j]`, so handing it h -- which is
        // already input + output -- would count the input a second time through `comb`. The f64
        // driver names this same trap at its MLA arm; here `attn_out` is a separate vector, so the
        // differencing trick that driver needs is unnecessary.
        if let Some(hp) = attn_hp.as_ref() {
            let out64: Vec<f64> = attn_out.iter().map(|v| *v as f64).collect();
            hc_streams = hp.next_state(&hc_streams, &out64, cfg.hc_count);
        }
        if hc_taps && !hc_streams.is_empty() {
            let s: f64 = hc_streams.iter().flat_map(|v| v.iter()).sum();
            eprintln!("[tap] hc_attn_post-{layer} {s:.6}");
        }

        let mut ffn_hp = None;
        if hc_on {
            let hp = hc_params(
                cache,
                g,
                layer,
                ["hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"],
                &hc_streams,
                cfg,
            )?;
            h = hp
                .block_input(&hc_streams, cfg.hc_count)
                .iter()
                .map(|v| *v as f32)
                .collect();
            ffn_hp = Some(hp);
        }

        let t0 = std::time::Instant::now();
        let pln = dispatch_rms_norm(&h, cache.attn_weight(&pln_name), cfg.rms_norm_eps, dispatch);
        if prof { t_rms_ns += t0.elapsed().as_nanos(); }

        let t0 = std::time::Instant::now();
        // ROUND 514: three clocks opened beside `t0` and closed beside its elapsed, so all of
        // them bracket exactly the same statements -- the round-506 rule, now for a bucket
        // whose work does not all happen on this thread.
        let c0 = thread_cpu_ns();
        let p0 = proc_cpu_ns();
        // Named before the dispatch, as `attn_branch` is, so the elapsed time below lands in
        // the counter matching the arm that actually ran.
        let mlp_is_moe = layer >= cfg.first_k_dense_replace;
        let mlp_out = if layer < cfg.first_k_dense_replace {
            let gate = cache.attn_weight(&gguf_name(layer, "ffn_gate"));
            let up = cache.attn_weight(&gguf_name(layer, "ffn_up"));
            let down = cache.attn_weight(&gguf_name(layer, "ffn_down"));
            dispatch_swiglu_mlp(&pln, hidden, cfg.intermediate_size, gate, up, down, dispatch)
        } else {
            moe_stream(&pln, 1, cfg, g, layer, Some(cache), dispatch)?
        };
        if prof {
            // Closed thread, process, wall -- the same order they were opened in.
            let c = thread_cpu_ns().saturating_sub(c0);
            let pcpu = proc_cpu_ns().saturating_sub(p0);
            let d = t0.elapsed().as_nanos();
            t_mlp_ns += d;
            c_mlp_ns += c;
            p_mlp_ns += pcpu;
            if mlp_is_moe {
                t_mlp_moe_ns += d;
                p_mlp_moe_ns += pcpu;
            } else {
                t_mlp_dense_ns += d;
                p_mlp_dense_ns += pcpu;
            }
            // Zero here is the EXPECTED reading and is the point: it shows the check round 510
            // relies on cannot see this bucket's failure mode.
            if c > d {
                mlp_cpu_over_wall += 1;
            }
            t_mlp_per_layer.push(d);
            p_mlp_per_layer.push(pcpu);
            c_mlp_per_layer.push(c);
        }
        // ROUND 490: the FFN OUTPUT's own rms, before the residual add, matching the driver's
        // `MOE blkN: out rms` line. The attention halves agree; this is the half that does not.
        if std::env::var_os("DS4_GLM_BLOCK_RMS").is_some() {
            let ss: f64 = mlp_out.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            eprintln!(
                "[stream] block {layer}: ffn rms {:.4} first {:?}",
                (ss / hidden as f64).sqrt(),
                &mlp_out[..3.min(mlp_out.len())]
            );
        }
        if let Some(hp) = ffn_hp.as_ref() {
            let out64: Vec<f64> = mlp_out.iter().map(|v| *v as f64).collect();
            hc_streams = hp.next_state(&hc_streams, &out64, cfg.hc_count);
        }
        if hc_taps {
            let f: f64 = mlp_out.iter().map(|v| *v as f64).sum();
            eprintln!("[tap] ffn_out-{layer} {f:.6}");
            if !hc_streams.is_empty() {
                let s: f64 = hc_streams.iter().flat_map(|v| v.iter()).sum();
                eprintln!("[tap] l_out-{layer} {s:.6}");
            }
        }
        for i in 0..hidden {
            h[i] += mlp_out[i];
        }
        // ROUND 488: PER-BLOCK rms, in the SAME FORM examples/glm53_block0.rs prints.
        //
        // That driver is an INDEPENDENT f64 implementation of the same 45 blocks and the same tied
        // head. On token 785 it answers 67406 and this engine answers 6908, so one of them is
        // wrong about this model -- and round 485's agreement between this engine's two paths
        // cannot say which, because those paths share every operator. Printing the same quantity
        // in the same shape makes the FIRST divergent block readable by diffing two logs, instead
        // of arguing from the final token, which is where every explanation looks plausible.
        if std::env::var_os("DS4_GLM_BLOCK_RMS").is_some() {
            let ss: f64 = h.iter().map(|v| (*v as f64) * (*v as f64)).sum();
            eprintln!("[stream] block {layer}: rms {:.4}", (ss / hidden as f64).sqrt());
        }
    }

    cache.n_pos += 1;

    let fn_name = gguf_name(0, "final_norm");
    let lm_name = gguf_name(0, "lm_head");
    cache.ensure_attn_cached(&fn_name, g, None)?;
    // Round 346: lm_head is Q8_0 in the checkpoint; caching it as f32 was 2.54 GB of warm-up
    // (the largest single item left in prefill's "other") and every token then read 4x the bytes.
    cache.ensure_attn_cached_or_raw(&lm_name, g, dispatch, vocab, hidden)?;
    let t_lm = std::time::Instant::now();
    let fnorm = dispatch_rms_norm(&h, cache.attn_weight(&fn_name), cfg.rms_norm_eps, dispatch);
    let logits = attn_matvec(cache, g, &lm_name, &fnorm, vocab, dispatch);
    let lm_ns = t_lm.elapsed().as_nanos();
    if crate::op_timer::enabled() {
        crate::op_timer::record("glm_lm_head", lm_ns);
    }

    if prof {
        let total_ms = step_t0.elapsed().as_millis();
        let rms_ms = t_rms_ns / 1_000_000;
        let attn_ms = t_attn_ns / 1_000_000;
        let attn_mla_ms = t_attn_mla_ns / 1_000_000;
        let attn_kda_ms = t_attn_kda_ns / 1_000_000;
        let attn_std_ms = t_attn_std_ns / 1_000_000;
        let mlp_ms = t_mlp_ns / 1_000_000;
        let lm_ms = lm_ns / 1_000_000;
        let other_ms = total_ms.saturating_sub(rms_ms + attn_ms + mlp_ms + lm_ms);
        eprintln!(
            "[decode-prof] pos={pos} total={total_ms}ms  rms={rms_ms}ms attn={attn_ms}ms mlp={mlp_ms}ms lm_head={lm_ms}ms other={other_ms}ms"
        );
        // ROUND 506: the attn split. `std` is expected to stay 0 on GLM 5.3; a non-zero value
        // there means a block was classified as standard MHA, which for this checkpoint is the
        // round-458 misroute coming back.
        eprintln!(
            "[attn-split] pos={pos} attn={attn_ms}ms  mla={attn_mla_ms}ms kda={attn_kda_ms}ms std={attn_std_ms}ms"
        );
        // ROUND 510: the same split on the thread-CPU clock, plus the premise check.
        // `over_wall` must be 0. Reported on every run rather than asserted, so the number that
        // would invalidate the instrument sits in the same log as the numbers it invalidates.
        eprintln!(
            "[attn-cpu] pos={pos} attn={}ms  mla={}ms kda={}ms std={}ms  over_wall={cpu_over_wall}/{} max_excess={cpu_over_wall_max_ns}ns",
            c_attn_ns / 1_000_000,
            c_attn_mla_ns / 1_000_000,
            c_attn_kda_ns / 1_000_000,
            c_attn_std_ns / 1_000_000,
            c_attn_per_layer.len()
        );
        // ROUND 514: THE CONTROL LINE, printed before any MoE figure it licenses.
        //
        // `kda_ratio` is the control proper -- proc over thread on the one sub-bucket measured
        // to be single-threaded (wall/thread 0.99), where the two clocks must therefore time
        // the same work. `mla_ratio` is printed beside it as the counter-example that made the
        // whole-bucket version useless, and `ratio` for the mixed bucket is kept only so the
        // two lines cannot be confused for each other in an old log.
        eprintln!(
            "[attn-cpu-proc] pos={pos} proc={}ms thread={}ms wall={}ms ratio={:.3}  kda_proc={}ms kda_thread={}ms kda_ratio={:.3}  mla_proc={}ms mla_thread={}ms mla_ratio={:.3}  std_proc={}ms",
            p_attn_ns / 1_000_000,
            c_attn_ns / 1_000_000,
            t_attn_ns / 1_000_000,
            if c_attn_ns > 0 { p_attn_ns as f64 / c_attn_ns as f64 } else { f64::NAN },
            p_attn_kda_ns / 1_000_000,
            c_attn_kda_ns / 1_000_000,
            if c_attn_kda_ns > 0 { p_attn_kda_ns as f64 / c_attn_kda_ns as f64 } else { f64::NAN },
            p_attn_mla_ns / 1_000_000,
            c_attn_mla_ns / 1_000_000,
            if c_attn_mla_ns > 0 { p_attn_mla_ns as f64 / c_attn_mla_ns as f64 } else { f64::NAN },
            // ROUND 517: printed rather than dropped. This counter was accumulated and never read
            // since round 514, which the compiler reported as a dead assignment. It is the
            // non-KDA, non-MLA attention branch: on GLM 5.3 it should read 0, and a NON-zero value
            // means a block took a path the per-branch split does not account for -- which is
            // exactly the kind of silent gap that made `c_attn_mla_ns` a 13x undercount for four
            // rounds before anyone printed it.
            p_attn_std_ns / 1_000_000,
        );
        // ROUND 514: the MLP bucket, the dominant 64% of a round-513 token.
        //
        // `thread` is the CALLER's on-core time and is a SMALL fraction of wall -- 1.8%
        // measured -- so the work is on other threads. `over_wall=0` alongside that is not a
        // clean bill of health; it is the demonstration that the `cpu > wall` check cannot see
        // an undercount. `par` = proc/wall is the effective parallelism, and it is a figure
        // to be read ONLY when `kda_ratio` on the line above is near 1 -- a contaminated
        // process clock makes `par` look like a result while measuring something else.
        eprintln!(
            "[mlp-cpu] pos={pos} wall={}ms proc={}ms thread={}ms  moe_wall={}ms moe_proc={}ms  dense_wall={}ms dense_proc={}ms  thread_over_wall={:.3} par={:.2} over_wall={mlp_cpu_over_wall}/{}",
            t_mlp_ns / 1_000_000,
            p_mlp_ns / 1_000_000,
            c_mlp_ns / 1_000_000,
            t_mlp_moe_ns / 1_000_000,
            p_mlp_moe_ns / 1_000_000,
            t_mlp_dense_ns / 1_000_000,
            p_mlp_dense_ns / 1_000_000,
            if t_mlp_ns > 0 { c_mlp_ns as f64 / t_mlp_ns as f64 } else { f64::NAN },
            if t_mlp_ns > 0 { p_mlp_ns as f64 / t_mlp_ns as f64 } else { f64::NAN },
            t_mlp_per_layer.len()
        );
        // ROUND 518: WHERE INSIDE THE MoE BUCKET THE CPU GOES, split along the only line the job
        // tags make available: routed experts against the shared expert.
        //
        // `identity` is the control and it is printed FIRST in the reading order that matters: it
        // is (routed + shared) over the process clock's own measurement of the same two waves,
        // taken from outside. At 1.0 the per-job clocks account for the whole bucket and the
        // shares below are shares of it. Below 1.0 the remainder is work the jobs do not cover --
        // job-vector construction, the `acts`/`ys` allocations, the per-expert `to_vec()` copies,
        // the router, the raw-plane lookup and the fold -- and that remainder is then itself a
        // result, not an error term to be ignored.
        //
        // `routed_gmac_per_cpu_s` is comparable to round 517's single-core 3.000 BY CONSTRUCTION:
        // both are MACs divided by on-core nanoseconds of the threads that did them. The MAC count
        // is derived from the checkpoint's own metadata, not assumed -- `num_experts_per_tok`
        // routed experts, each three matrices of hidden x moe_intermediate_size, over the MoE
        // blocks of the trunk.
        // ROUND 523: THE SAME SPLIT FOR THE ARM THAT ACTUALLY RUNS, plus `linear`'s spawn
        // decomposition. Printed before the round-518 line because on this checkpoint the
        // round-518 line reports jobs=0 by construction -- `all_q2k` is false, so
        // `moe_q2k_two_waves` is never entered. Keeping both makes that visible rather than
        // looking like a missing measurement.
        //
        // `identity` here is (dequant + mlp) / expert_wall summed over fallback jobs: at 1.0 the
        // two phases account for the whole expert job, and any shortfall is the `raw_expert`
        // lookups and whatever else the closure does, which is then itself a result.
        //
        // `lin_overhead` is 1 - max_band/scope over every `linear` call: the critical path's
        // spawn, join, scheduling delay and imbalance TOGETHER. It is an UPPER BOUND on spawn
        // cost and must not be quoted as spawn time.
        {
            let (sh_b, sh_o, sh_wall, sh_jobs, sh_alloc, sh_cached) = shared_prof_read();
            // ROUND 526: 25.166 MMAC per shared expert per block (3 planes, 4096 x 2048); 8x that
            // routed. The MAC counts are geometry, not a measurement; the denominators are not.
            eprintln!(
                "[shared] pos={pos} jobs={sh_jobs} borrowed={sh_b} owned={sh_o} alloc={sh_alloc} \
                 cached={sh_cached} wall_sum={:.3}s gmac={:.3} planes_dequantised_MB={:.0}",
                sh_wall as f64 / 1e9,
                // ROUND 527: MACs from the DOT count, not the job count. The ablation arms run a
                // job without computing a dot, and the job-count form reported 1.057 GMAC for
                // arms that performed none -- caught by this round's own gate.
                0.025166_f64 * (sh_jobs.saturating_sub(sh_alloc / 3)) as f64,
                sh_o as f64 * 4096.0 * 2048.0 * 4.0 / 1e6
            );
            let (fb_deq, fb_mlp, fb_exp, fb_jobs) = moe_fb_split_read();
            let (lc, ls, lscope, lband, lser) = crate::glm5_ref::linear_prof_read();
            let ident = if fb_exp > 0 {
                (fb_deq + fb_mlp) as f64 / fb_exp as f64
            } else {
                0.0
            };
            let deq_share = if fb_deq + fb_mlp > 0 {
                fb_deq as f64 / (fb_deq + fb_mlp) as f64
            } else {
                0.0
            };
            let lin_overhead = if lscope > 0 {
                1.0 - lband as f64 / lscope as f64
            } else {
                0.0
            };
            let (d_min, d_maj, d_inb) = faults_delta();
            eprintln!(
                "[faults] pos={pos} minflt={d_min} majflt={d_maj} inblock={d_inb} \
                 (RUSAGE_SELF delta over this token; counts, not times -- see FaultCounts)"
            );
            eprintln!(
                "[moe-fb] pos={pos} jobs={fb_jobs} dequant_wall={}ms mlp_wall={}ms expert_wall={}ms \
                 identity={ident:.4} dequant_share={deq_share:.4} | linear calls={lc} spawns={ls} \
                 serial_calls={lser} scope_wall={}ms max_band_wall={}ms lin_overhead={lin_overhead:.4} \
                 ns_per_spawn_upper={:.1}",
                fb_deq / 1_000_000,
                fb_mlp / 1_000_000,
                fb_exp / 1_000_000,
                lscope / 1_000_000,
                lband / 1_000_000,
                if ls > 0 {
                    (lscope.saturating_sub(lband)) as f64 / ls as f64
                } else {
                    0.0
                }
            );
        }
        let (routed_ns, shared_ns, jobs) = moe_cpu_split_read();
        let moe_blocks = n_transformer.saturating_sub(cfg.first_k_dense_replace);
        let routed_macs = 3.0
            * (cfg.hidden_size as f64)
            * (cfg.moe_intermediate_size as f64)
            * (cfg.num_experts_per_tok as f64)
            * (moe_blocks as f64);
        eprintln!(
            "[moe-split] pos={pos} routed_cpu={}ms shared_cpu={}ms sum={}ms moe_proc={}ms identity={:.4}              shared_share={:.4} jobs={jobs} moe_blocks={moe_blocks} routed_gmac={:.3} routed_gmac_per_cpu_s={:.4}",
            routed_ns / 1_000_000,
            shared_ns / 1_000_000,
            (routed_ns + shared_ns) / 1_000_000,
            p_mlp_moe_ns / 1_000_000,
            if p_mlp_moe_ns > 0 { (routed_ns as u128 + shared_ns as u128) as f64 / p_mlp_moe_ns as f64 } else { f64::NAN },
            if routed_ns + shared_ns > 0 { shared_ns as f64 / (routed_ns + shared_ns) as f64 } else { f64::NAN },
            routed_macs / 1e9,
            if routed_ns > 0 { routed_macs / routed_ns as f64 } else { f64::NAN },
        );
        // Per-layer, `layer:microseconds`, one line per clock in the same layer order, so a
        // single block's three figures read off the three lines without re-deriving anything.
        for (label, series) in [
            ("wall", &t_mlp_per_layer),
            ("proc", &p_mlp_per_layer),
            ("thread", &c_mlp_per_layer),
        ] {
            let row: Vec<String> = series
                .iter()
                .enumerate()
                .map(|(l, ns)| format!("{l}:{}", ns / 1_000))
                .collect();
            eprintln!("[mlp-blocks-{label}] pos={pos} n={} us {}", row.len(), row.join(" "));
        }
        // ROUND 507: one line per branch, `layer:microseconds` in layer order. Microseconds
        // because an MLA block is about 4 ms and milliseconds would quantise it to one digit.
        for (tag, label) in [(1u8, "kda"), (0u8, "mla"), (2u8, "std")] {
            let series: Vec<String> = t_attn_per_layer
                .iter()
                .zip(attn_branch_of.iter())
                .enumerate()
                .filter(|(_, (_, b))| **b == tag)
                .map(|(l, (ns, _))| format!("{l}:{}", ns / 1_000))
                .collect();
            if !series.is_empty() {
                eprintln!("[attn-blocks] pos={pos} {label} n={} us {}", series.len(), series.join(" "));
                // ROUND 510: the CPU series for the same layers in the same order, so a
                // per-layer pair reads off the two lines without re-deriving the partition.
                let cpu_series: Vec<String> = c_attn_per_layer
                    .iter()
                    .zip(attn_branch_of.iter())
                    .enumerate()
                    .filter(|(_, (_, b))| **b == tag)
                    .map(|(l, (ns, _))| format!("{l}:{}", ns / 1_000))
                    .collect();
                eprintln!(
                    "[attn-blocks-cpu] pos={pos} {label} n={} us {}",
                    cpu_series.len(),
                    cpu_series.join(" ")
                );
            }
        }
    }
    Ok(logits)
}

/// CPU MTP (nextn) drafter reference — the clean reference for the Metal
/// `mtp_draft_step`, mirroring vLLM's GLM-4.5 MTP forward with the validated CPU
/// primitives (no k_abs cache / idx_k fusion). Given the main model's pre-final-norm
/// hidden `h_final` and the just-produced `next_tok`, predicts the token after that.
/// `mtp_cache` is the MTP layer's own 1-layer KV cache. Returns draft logits.
pub fn mtp_draft_step_cpu(
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    h_final: &[f32],
    next_tok: usize,
    pos: usize,
    mtp_cache: &mut Glm5KvCache,
) -> Result<Vec<f32>> {
    use crate::glm5_ref::{linear, rms_norm};
    let hidden = cfg.hidden_size;
    let vocab = cfg.vocab_size;
    let eps = cfg.rms_norm_eps;
    let l = n_transformer_layers(cfg, g);

    // enorm(embed(next_tok)) ; hnorm(h_final) ; eh_proj(cat[embed, hidden]).
    let embed = g.dequant_row(&gguf_name(0, "embed"), next_tok, vocab)?;
    let enorm_w = g.dequant_name(&format!("blk.{l}.nextn.enorm.weight"))?;
    let hnorm_w = g.dequant_name(&format!("blk.{l}.nextn.hnorm.weight"))?;
    let e_norm = rms_norm(&embed, 1, hidden, &enorm_w, eps);
    let h_norm = rms_norm(h_final, 1, hidden, &hnorm_w, eps);
    let mut concat = vec![0.0f32; 2 * hidden];
    concat[..hidden].copy_from_slice(&e_norm);
    concat[hidden..].copy_from_slice(&h_norm);
    let eh = g.dequant_name(&format!("blk.{l}.nextn.eh_proj.weight"))?;
    let x = linear(&concat, 1, 2 * hidden, &eh, hidden);
    drop(eh);

    // blk.L transformer layer (own KV cache).
    let w_in = g.dequant_name(&gguf_name(l, "input_layernorm"))?;
    let xin = rms_norm(&x, 1, hidden, &w_in, eps);
    let lt = *cfg.indexer_types.get(l).unwrap_or(&LayerType::Full);
    let (attn_out, _topk) =
        attention_decode_step_inner(&xin, pos, cfg, g, l, 0, lt, None, mtp_cache, None)?;
    let mut h = x;
    for i in 0..hidden {
        h[i] += attn_out[i];
    }
    let w_pln = g.dequant_name(&gguf_name(l, "post_attention_layernorm"))?;
    let pln = rms_norm(&h, 1, hidden, &w_pln, eps);
    let mlp = moe_stream(&pln, 1, cfg, g, l, None, None)?;
    for i in 0..hidden {
        h[i] += mlp[i];
    }

    // shared_head_norm + shared lm_head.
    let shn = g.dequant_name(&format!("blk.{l}.nextn.shared_head_norm.weight"))?;
    let fnorm = rms_norm(&h, 1, hidden, &shn, eps);
    let lm = g.dequant_name(&gguf_name(0, "lm_head"))?;
    Ok(linear(&fnorm, 1, hidden, &lm, vocab))
}

/// One-position attention against the growing cache. `x` is the single new
/// token's RMS-normed hidden `[hidden]` at absolute position `pos`. Appends this
/// token's `(kv_latent, k_pe, idx_k)` to `kv`, then attends the new query over
/// all `pos+1` cached positions. Returns `(attn_out[hidden], indexer_topk)`.
/// Standard multi-head attention decode step for non-MLA layers.
/// Caches raw K/V in `kv.std_k` / `kv.std_v`.

/// RESOLVE A ROLE TO THE TENSOR NAME THIS CHECKPOINT USES.
///
/// `model_names::candidates` knows every spelling a role has across GLM and Kimi; this picks the
/// one the file actually carries, so the plane can be cached BY NAME in [`Glm5KvCache`].
/// Dequantising a KDA block's planes costs over a gigabyte per block, so caching by name -- rather
/// than calling `dequant_any` per step the way the examples do -- is what makes a decode step
/// possible at all rather than merely correct.

/// THE TENSORS A LINEAR-ATTENTION BLOCK IS MADE OF, in one place.
///
/// ROUND 485. Two arms now read them -- the cached decode step and the cacheless whole-sequence
/// forward -- and they must differ ONLY in where the bytes come from, never in WHICH tensor or
/// WHAT width. Rounds 482-483 spent two rounds collapsing exactly this kind of duplication in the
/// examples; this list and the two helpers under it are what stop it growing back here.
///
/// The output gate is not in the list because its SHAPE varies: GLM factorises it into `g_a`/`g_b`,
/// Kimi applies a single `g`. Each arm resolves that pair itself.
const KDA_ROLES: [&str; 13] = [
    "norm", "q", "k", "v", "q_conv", "k_conv", "v_conv", "dt_bias", "beta", "f_a", "f_b", "o_norm",
    "output",
];

/// BOTH WIDTHS FROM TENSORS: `head_dim` is `kda_o_norm`'s own length, `heads` follows from `kda_q`.
///
/// The examples still hard-code 128 here (`examples/glm53_block0.rs`), which is right for both
/// checkpoints in hand and is the same class of constant as the hard-coded 256 that round 479
/// found in the latent-attention config.
fn kda_widths(o_norm: &[f32], q: &[f32], d: usize, layer: usize) -> Result<(usize, usize)> {
    let head_dim = o_norm.len();
    anyhow::ensure!(head_dim > 0, "block {layer}: kda_o_norm is empty");
    let q_len = q.len();
    anyhow::ensure!(
        q_len % (d * head_dim) == 0,
        "block {layer}: kda_q is {q_len}, not a multiple of d {d} x head_dim {head_dim}"
    );
    let heads = q_len / (d * head_dim);
    anyhow::ensure!(heads > 0, "block {layer}: kda_q implies zero heads");
    Ok((heads, head_dim))
}

/// ROUND 450: READ the gate lower bound. It selects a DIFFERENT decay form in `kda_block::step`,
/// so a checkpoint that declares it and an engine that ignores it compute different models.
fn kda_gate_lower_bound(g: &ShardedGguf) -> Option<f64> {
    // THE CHECKPOINT'S OWN KEY IS `kda.gate_lower_bound`. GLM-5.3-Flash-Q2 declares
    // `glm5-next.kda.gate_lower_bound = F32(-5.0)`; the earlier suffix
    // `linear_attention.gate_lower_bound` does not exist in this file, so the lookup missed and
    // `step` silently took the SOFTPLUS branch. Round 679 measured the result: the gate was
    // 2.36x too negative with `dt` and `a_log` already matching the reference.
    for suffix in ["kda.gate_lower_bound", "linear_attention.gate_lower_bound"] {
        if let Some((_, v)) = g
            .meta_gguf()
            .meta
            .iter()
            .find(|(k, _)| k.ends_with(suffix))
        {
            if let crate::gguf::MetaValue::F32(x) = v {
                return Some(*x as f64);
            }
        }
    }
    None
}

/// ONE LINEAR-ATTENTION BLOCK'S PLANES, dequantised and owned.
///
/// For the CACHELESS forward only. The decode step must never use this: dequantising a block's
/// planes costs over a gigabyte, which is per-token there and once per call here.
struct KdaPlanes {
    by_role: Vec<(&'static str, Vec<f32>)>,
    gate: (Option<Vec<f32>>, Option<Vec<f32>>, Option<Vec<f32>>),
    a_log: Vec<f32>,
    heads: usize,
    head_dim: usize,
    glb: Option<f64>,
}

impl KdaPlanes {
    fn load(g: &ShardedGguf, layer: usize, d: usize) -> Result<Self> {
        let mut by_role: Vec<(&'static str, Vec<f32>)> = Vec::with_capacity(KDA_ROLES.len());
        for role in KDA_ROLES {
            by_role.push((role, crate::model_names::dequant_any(g, layer, role)?));
        }
        let pick = |role: &str| -> &[f32] {
            &by_role.iter().find(|(r, _)| *r == role).expect("every role was just loaded").1
        };
        let (heads, head_dim) = kda_widths(pick("o_norm"), pick("q"), d, layer)?;
        // The gate's shape says which model this is; one of the two arms is always None.
        let gate = match crate::model_names::dequant_any(g, layer, "g") {
            Ok(w) => (Some(w), None, None),
            Err(_) => (
                None,
                Some(crate::model_names::dequant_any(g, layer, "g_a")?),
                Some(crate::model_names::dequant_any(g, layer, "g_b")?),
            ),
        };
        // ROUND 464: `ssm_a` holds `-exp(A_log)`, not `A_log`.
        let a_log = crate::model_names::load_a_log(g, layer, heads)?
            .iter()
            .map(|v| *v as f32)
            .collect();
        Ok(KdaPlanes { by_role, gate, a_log, heads, head_dim, glb: kda_gate_lower_bound(g) })
    }

    fn get(&self, role: &str) -> &[f32] {
        &self.by_role.iter().find(|(r, _)| *r == role).expect("role is in KDA_ROLES").1
    }

    fn weights(&self) -> crate::kda_block::KdaWeights<'_> {
        let out_gate = match (&self.gate.0, &self.gate.1, &self.gate.2) {
            (Some(w), _, _) => crate::kda_block::KdaOutGate::Direct(w),
            (None, Some(a), Some(b)) => crate::kda_block::KdaOutGate::LowRank { a, b },
            _ => unreachable!("load() sets either the direct gate or both low-rank halves"),
        };
        crate::kda_block::KdaWeights {
            attn_norm: self.get("norm"),
            q: self.get("q"),
            k: self.get("k"),
            v: self.get("v"),
            q_conv: self.get("q_conv"),
            k_conv: self.get("k_conv"),
            v_conv: self.get("v_conv"),
            a_log: &self.a_log,
            dt_bias: self.get("dt_bias"),
            beta: self.get("beta"),
            f_a: self.get("f_a"),
            f_b: self.get("f_b"),
            o_norm: self.get("o_norm"),
            out_gate,
            output: self.get("output"),
        }
    }
}

/// THE WHOLE PREFIX THROUGH ONE LINEAR-ATTENTION BLOCK, with a FRESH recurrence state.
///
/// ROUND 485, and the last refusal in this file. Takes the RAW hidden stream `[seq x hidden]`, not
/// the normed one -- `kda_n` applies the block's input norm itself (round 478 lost a round to that
/// distinction) -- and returns the block's output rows to add into the residual stream.
///
/// THE STATE IS FRESH EVERY CALL AND THIS FUNCTION CANNOT HAND IT ON. That is correct for its only
/// caller, [`generate_greedy`], which re-runs the whole prefill each step by design. It is a TRAP
/// for any future caller that treats this as a prefill and then calls [`decode_step`]: a linear
/// attention block's entire history is that state, so the continuation would silently restart the
/// recurrence at token zero while the latent-attention blocks continued correctly from their kv
/// cache. Decoding after a prefill needs the cached arm, which keeps its state in
/// [`Glm5KvCache::kda`]; this one is for whole-sequence recompute only.
fn kda_stream(
    h: &[f32],
    seq: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
) -> Result<Vec<f32>> {
    let d = cfg.hidden_size;
    anyhow::ensure!(h.len() == seq * d, "hidden stream is {} not seq {seq} x d {d}", h.len());
    let planes = KdaPlanes::load(g, layer, d)?;
    let xs: Vec<Vec<f64>> = (0..seq)
        .map(|s| h[s * d..s * d + d].iter().map(|v| *v as f64).collect())
        .collect();
    let ys = crate::kda_block::kda_n(
        &planes.weights(),
        &xs,
        planes.heads,
        planes.head_dim,
        d,
        cfg.rms_norm_eps as f64,
        planes.glb,
        &mut crate::kda_block::KdaState::new(planes.heads, planes.head_dim),
        None,
    );
    anyhow::ensure!(ys.len() == seq, "kda_n returned {} rows for {seq} tokens", ys.len());
    let mut out = vec![0.0f32; seq * d];
    for (s, row) in ys.iter().enumerate() {
        anyhow::ensure!(row.len() == d, "row {s} is {} not hidden-wide {d}", row.len());
        for (i, v) in row.iter().enumerate() {
            anyhow::ensure!(
                v.is_finite(),
                "block {layer} row {s} channel {i} is not finite in its linear-attention output"
            );
            out[s * d + i] = *v as f32;
        }
    }
    Ok(out)
}

fn kda_tensor_name(g: &ShardedGguf, layer: usize, role: &str) -> Result<String> {
    let cands = crate::model_names::candidates(layer, role);
    cands.iter().find(|n| g.contains(n)).cloned().ok_or_else(|| {
        anyhow::anyhow!("block {layer} carries no tensor for role '{role}'; tried {cands:?}")
    })
}

/// ONE DECODE STEP OF A LINEAR-ATTENTION BLOCK.
///
/// ROUND 484. Until now this stream REFUSED these blocks -- 34 of GLM-5.3-Flash's 46 and 69 of
/// Kimi K3's 93 -- so neither model could produce a token here at all. The arithmetic is
/// `kda_block::kda_n`, checked against an oracle component by component in rounds 454-456 and 465
/// and lifted out of the examples in round 482. This function only resolves tensors, caches their
/// planes, and carries the recurrence state.
///
/// IT TAKES THE RAW HIDDEN STATE, not the normed one: `kda_n` applies the block's input norm
/// itself. Its sibling [`attention_decode_step`] takes the ALREADY-NORMED state, and round 478
/// spent a whole round attributing an 8% divergence to a defect when it was only that difference
/// inside a test harness -- which is why the distinction is spelled out here rather than implied.
///
/// A KDA BLOCK HAS NO KEY/VALUE CACHE. Its whole history is the fixed-size state in
/// `cache.kda[layer]`, so these blocks decode in constant memory while the MLA blocks grow with
/// position. The state is taken out, stepped, and put back, which is also what keeps the borrow of
/// the weight planes disjoint from the borrow of the state.
///
/// BOTH WIDTHS COME FROM TENSORS: `head_dim` is `kda_o_norm`'s own length and `heads` follows from
/// `kda_q`. The examples hard-code 128, correct for both checkpoints in hand and exactly the kind
/// of constant that stopped the prefill serving Kimi for twenty rounds.
/// ROUND 510: THIS THREAD'S OWN CPU NANOSECONDS.
///
/// Rounds 508 and 509 both aborted without testing their hypothesis, and both because the
/// instrument was WALL CLOCK and therefore needed a quiet host. This box is shared with
/// another agent whose work outlasts any wait worth budgeting, so round 509's answer -- a
/// more precise gate -- was a more precise way to decline to measure.
///
/// `CLOCK_THREAD_CPUTIME_ID` counts only the time this thread was actually ON a core, so it
/// measures the KDA matvec's own instructions nearly independently of what else the host is
/// doing. Round 508 already had the evidence that this works: rounds 506 and 507 differ 2.7x
/// in `real` and 4% in `user`.
///
/// THE PREMISE IS CHECKABLE, AND IS CHECKED. A per-thread clock sees the whole bucket only if
/// the bucket does not spawn threads. Nothing in the attention path does today (no rayon, no
/// spawn in kda_block.rs, mla_block.rs, attn_dispatch.rs or `kda_decode_step`), but that is a
/// property of the code as it stands, not a guarantee -- so `[attn-cpu]` reports the count of
/// layers where CPU exceeded wall. That count must be 0; a non-zero value means the path now
/// threads and every CPU figure here is an undercount.
fn thread_cpu_ns() -> u128 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid, owned, correctly-aligned timespec, and clock_gettime only
    // writes through the pointer. CLOCK_THREAD_CPUTIME_ID is available on macOS >= 10.12 and
    // on Linux. A failure leaves `ts` zeroed, which shows up as a zero delta rather than as a
    // silently plausible number.
    unsafe {
        libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts);
    }
    ts.tv_sec as u128 * 1_000_000_000 + ts.tv_nsec as u128
}

/// ROUND 514. CPU time summed over EVERY thread of this process.
///
/// WHY A SECOND CLOCK, AND WHY NOT THE THREAD CLOCK ROUND 513 NAMED. Round 513 recorded its
/// next action as "instrument the MoE bucket with the same thread clock". That premise is
/// false for this bucket: measured, the caller's thread clock reads 32 ms against the
/// bucket's 1840 ms of wall -- 1.8% -- so it would have returned a small, stable, entirely
/// meaningless number. Round 510's premise check could not have caught it, because that check
/// tests `cpu > wall` and therefore only ever catches a thread clock OVERcounting.
///
/// WHAT THE UNDERCOUNT IS *NOT*. This comment first said the work goes to
/// `crate::pool::par_for` and that the pool is why the caller's clock misses it. That was
/// read off the source and it is REFUTED by sweeping the one knob that sets the pool's width:
/// at `DS4_POOL_THREADS` = 1, 4 and 20 the MoE bucket's process-over-wall ratio reads 9.54,
/// 8.94 and 9.48 -- flat. A single pool worker plus the submitter cannot produce 9.5, so
/// whatever runs this bucket is not bounded by the pool, and the mechanism is left UNNAMED
/// here rather than replaced with a second guess. The undercount is measured; its cause is
/// not yet established.
///
/// `CLOCK_PROCESS_CPUTIME_ID` sums every thread, which is the quantity "how much CPU work
/// does this bucket do" regardless of how many threads do it. That reading is legitimate here
/// for one specific reason: an idle pool costs nothing. `pool.rs` parks its workers on
/// `cv_work` (a `Condvar`), so a blocked worker is off-core and contributes no CPU; a
/// spinning pool would have made every process-clock figure in this file a measure of the
/// spin instead of the work.
///
/// THE PREMISE IS CHECKABLE AND IS CHECKED, by the attention bucket rather than by assertion.
/// Attention spawns nothing, so there the two clocks must measure the same work and agree.
/// `[attn-cpu]` therefore prints BOTH, and the process figure's claim to be read on the MoE
/// bucket rests on that agreement -- not on the belief that nothing else in the process runs.
fn proc_cpu_ns() -> u128 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: identical contract to `thread_cpu_ns` above -- an owned, aligned timespec that
    // clock_gettime only writes through. CLOCK_PROCESS_CPUTIME_ID is available on macOS
    // >= 10.12 and on Linux, and a failure leaves `ts` zeroed, which reads as a zero delta.
    unsafe {
        libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts);
    }
    ts.tv_sec as u128 * 1_000_000_000 + ts.tv_nsec as u128
}

fn kda_decode_step(
    h: &[f32],
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    cache: &mut Glm5KvCache,
    dispatch: Option<&dyn KernelDispatcher>,
) -> Result<Vec<f32>> {
    let d = cfg.hidden_size;
    // The output gate's SHAPE says which model this is: GLM factorises it into a low-rank pair,
    // Kimi applies one matrix. Resolved here so `kda_n` never has to guess.
    let direct_gate = kda_tensor_name(g, layer, "g").ok();
    let mut roles: Vec<(&'static str, String)> = Vec::new();
    for role in KDA_ROLES {
        roles.push((role, kda_tensor_name(g, layer, role)?));
    }
    match &direct_gate {
        Some(n) => roles.push(("g", n.clone())),
        None => {
            roles.push(("g_a", kda_tensor_name(g, layer, "g_a")?));
            roles.push(("g_b", kda_tensor_name(g, layer, "g_b")?));
        }
    }
    for (_, name) in &roles {
        cache.ensure_attn_cached(name, g, None)?;
    }
    let name_of = |role: &str| -> String {
        roles.iter().find(|(r, _)| *r == role).expect("resolved above").1.clone()
    };
    let (n_onorm, n_q) = (name_of("o_norm"), name_of("q"));

    // Widths first, from the tensors, so the state can be sized before any plane is borrowed.
    let (heads, head_dim) =
        kda_widths(cache.attn_weight(&n_onorm), cache.attn_weight(&n_q), d, layer)?;

    // ROUND 464: `ssm_a` holds `-exp(A_log)`, not `A_log`. Tiny (one value per head), so it is
    // read per step rather than cached.
    let a_log: Vec<f32> = crate::model_names::load_a_log(g, layer, heads)?
        .iter()
        .map(|v| *v as f32)
        .collect();
    let glb = kda_gate_lower_bound(g);

    // Take the state out: this ends the mutable borrow before the planes are borrowed.
    let mut st = cache.kda[layer]
        .take()
        .unwrap_or_else(|| crate::kda_block::KdaState::new(heads, head_dim));

    let xs = vec![h.iter().map(|v| *v as f64).collect::<Vec<f64>>()];
    let out_gate = match &direct_gate {
        Some(n) => crate::kda_block::KdaOutGate::Direct(cache.attn_weight(n)),
        None => crate::kda_block::KdaOutGate::LowRank {
            a: cache.attn_weight(&name_of("g_a")),
            b: cache.attn_weight(&name_of("g_b")),
        },
    };
    let kw = crate::kda_block::KdaWeights {
        attn_norm: cache.attn_weight(&name_of("norm")),
        q: cache.attn_weight(&n_q),
        k: cache.attn_weight(&name_of("k")),
        v: cache.attn_weight(&name_of("v")),
        q_conv: cache.attn_weight(&name_of("q_conv")),
        k_conv: cache.attn_weight(&name_of("k_conv")),
        v_conv: cache.attn_weight(&name_of("v_conv")),
        a_log: &a_log,
        dt_bias: cache.attn_weight(&name_of("dt_bias")),
        beta: cache.attn_weight(&name_of("beta")),
        f_a: cache.attn_weight(&name_of("f_a")),
        f_b: cache.attn_weight(&name_of("f_b")),
        o_norm: cache.attn_weight(&n_onorm),
        out_gate,
        output: cache.attn_weight(&name_of("output")),
    };
    if std::env::var_os("DS4_KDA_TAPS").is_some() {
        crate::kda_block::KDA_TAP_LAYER
            .store(layer, std::sync::atomic::Ordering::Relaxed);
    }
    let ys = crate::kda_block::kda_n(
        &kw,
        &xs,
        heads,
        head_dim,
        d,
        cfg.rms_norm_eps as f64,
        glb,
        &mut st,
        dispatch,
    );
    drop(kw);
    if std::env::var_os("DS4_KDA_TAPS").is_some() {
        let s: f64 = ys.iter().flatten().sum();
        eprintln!("[kdatap] {layer} out {s:.6}");
    }
    cache.kda[layer] = Some(st);
    let row = ys.into_iter().next().expect("kda_n returns one row per input token");
    anyhow::ensure!(
        row.iter().all(|v| v.is_finite()),
        "block {layer} produced a non-finite value in its linear-attention output"
    );
    Ok(row.into_iter().map(|v| v as f32).collect())
}

fn attention_decode_step_standard(
    x: &[f32],
    pos: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    cache: &mut Glm5KvCache,
    dispatch: Option<&dyn KernelDispatcher>,
) -> Result<(Vec<f32>, Option<Vec<usize>>)> {
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let prof = glm_prof_on();

    let q_name = format!("blk.{layer}.attn_q.weight");
    let k_name = format!("blk.{layer}.attn_k.weight");
    let v_name = format!("blk.{layer}.attn_v.weight");
    let o_name = format!("blk.{layer}.attn_output.weight");

    let q_out_dim = g.dims_of(&q_name).map(|d| d[1] as usize).unwrap_or(hidden);
    let k_out_dim = g.dims_of(&k_name).map(|d| d[1] as usize).unwrap_or(hidden);
    let v_out_dim = g.dims_of(&v_name).map(|d| d[1] as usize).unwrap_or(k_out_dim);
    let head_dim = q_out_dim / nh;
    let n_kv_heads = k_out_dim / head_dim;
    let v_head_dim = v_out_dim / n_kv_heads;

    // Ensure attention weights are cached (dequant + Q8_0 requant + alias
    // registration happen on the first decode step per layer). With the raw plane path on, the
    // f32 plane for a tensor that path reads is NOT materialised: the four attention tensors are
    // 24 GB of f32 dequantised at warm-up for nothing, and that warm-up sits in the E wall.
    cache.ensure_attn_cached_or_raw(&q_name, g, dispatch, q_out_dim, hidden)?;
    cache.ensure_attn_cached_or_raw(&k_name, g, dispatch, k_out_dim, hidden)?;
    cache.ensure_attn_cached_or_raw(&v_name, g, dispatch, v_out_dim, hidden)?;
    cache.ensure_attn_cached_or_raw(&o_name, g, dispatch, hidden, q_out_dim)?;

    // Q/K/V projections: the cached f32 planes have stable addresses so the
    // dispatcher's Q8 alias table can recognise them by pointer identity.
    // All 3 go to NPU: even though CPU achieves higher per-byte bandwidth,
    // NPU uses separate HBM/DDR — keeping these on NPU leaves CPU DRAM free
    // for the MLA and MoE CPU paths that need it more.
    let t0 = std::time::Instant::now();
    let [q, k_new, v_new] = attn_qkv_matvecs(
        cache,
        g,
        [q_name.as_str(), k_name.as_str(), v_name.as_str()],
        x,
        [q_out_dim, k_out_dim, v_out_dim],
        dispatch,
    );

    let proj_ns = t0.elapsed().as_nanos();

    let kv = &mut cache.layers[layer];
    kv.std_k.extend_from_slice(&k_new);
    kv.std_v.extend_from_slice(&v_new);
    let n_kv = pos + 1;

    let scale = (head_dim as f32).powf(-0.5);
    let mut out = vec![0.0f32; q_out_dim];
    let t0 = std::time::Instant::now();

    // Parallel standard attention: each head writes to its own slice of `out`.
    let std_k = &kv.std_k;
    let std_v = &kv.std_v;
    std::thread::scope(|s| {
        let out_ptr = out.as_mut_ptr() as usize;
        let out_len = out.len();
        for h in 0..nh {
            let kv_h = h * n_kv_heads / nh;
            let q_off = h * head_dim;
            let q_slice = &q[q_off..q_off + head_dim];
            s.spawn(move || {
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len)
                };
                let mut scores = vec![f32::NEG_INFINITY; n_kv];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..n_kv {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_slice[d] * std_k[t * k_out_dim + kv_h * head_dim + d];
                    }
                    let s = dot * scale;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0f32;
                for t in 0..n_kv {
                    scores[t] = (scores[t] - max_s).exp();
                    denom += scores[t];
                }
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                for d in 0..v_head_dim {
                    let mut acc = 0.0f32;
                    for t in 0..n_kv {
                        acc += scores[t] * inv * std_v[t * v_out_dim + kv_h * v_head_dim + d];
                    }
                    out_slice[h * v_head_dim + d] = acc;
                }
            });
        }
    });

    let core_ns = t0.elapsed().as_nanos();

    // O projection, dispatched through NPU when available.
    let t0 = std::time::Instant::now();
    let attn_out = attn_matvec(cache, g, &o_name, &out, hidden, dispatch);
    let oproj_ns = t0.elapsed().as_nanos();

    if prof && layer == 0 {
        eprintln!(
            "[attn-prof] pos={pos} layer={layer} qkv_proj={}ms core_attn={}ms o_proj={}ms  n_kv={n_kv} nh={nh} hd={head_dim}",
            proj_ns / 1_000_000, core_ns / 1_000_000, oproj_ns / 1_000_000
        );
    }

    Ok((attn_out, None))
}

fn attention_decode_step(
    x: &[f32],
    pos: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    layer_type: LayerType,
    prev_topk: Option<&Vec<usize>>,
    cache: &mut Glm5KvCache,
    dispatch: Option<&dyn KernelDispatcher>,
) -> Result<(Vec<f32>, Option<Vec<usize>>)> {
    attention_decode_step_inner(x, pos, cfg, g, layer, layer, layer_type, prev_topk, cache, dispatch)
}

/// Inner MLA decode step. `layer` is the GGUF weight index; `cache_idx` is the
/// index into `cache.layers[]` (they differ for the MTP layer which uses a
/// 1-element cache).
fn attention_decode_step_inner(
    x: &[f32],
    pos: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    cache_idx: usize,
    layer_type: LayerType,
    prev_topk: Option<&Vec<usize>>,
    cache: &mut Glm5KvCache,
    dispatch: Option<&dyn KernelDispatcher>,
) -> Result<(Vec<f32>, Option<Vec<usize>>)> {
    let hidden = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let qk_nope = cfg.qk_nope_head_dim;
    let qk_rope = cfg.qk_rope_head_dim;
    let qhd = cfg.q_head_dim();
    let kv_lora = cfg.kv_lora_rank;
    let vhd = cfg.v_head_dim;
    let scale = (qhd as f32).powf(-0.5);
    let theta = cfg.rope_theta;
    let conv = cfg.rope_convention;

    let qa_name = gguf_name(layer, "q_a_proj");
    let qan_name = gguf_name(layer, "q_a_layernorm");
    let qb_name = gguf_name(layer, "q_b_proj");
    let kva_name = gguf_name(layer, "kv_a_proj_with_mqa");
    let kvan_name = gguf_name(layer, "kv_a_layernorm");
    let o_name = gguf_name(layer, "o_proj");
    let kb_name = gguf_name(layer, "k_b");
    let vb_name = gguf_name(layer, "v_b");

    // Cache all MLA weights upfront (dequant + Q8_0 alias for projection
    // weights; k_b/v_b cached without Q8 alias since they aren't matvecs).
    cache.ensure_attn_cached(&qa_name, g, dispatch)?;
    cache.ensure_attn_cached(&qan_name, g, dispatch)?;
    cache.ensure_attn_cached(&qb_name, g, dispatch)?;
    cache.ensure_attn_cached(&kva_name, g, dispatch)?;
    cache.ensure_attn_cached(&kvan_name, g, dispatch)?;
    cache.ensure_attn_cached(&o_name, g, dispatch)?;
    cache.ensure_attn_cached(&kb_name, g, None)?;
    cache.ensure_attn_cached(&vb_name, g, None)?;

    // qa/kva stay on NPU (small matrices — thread spawn overhead dominates for
    // CPU, and keeping NPU warm avoids cold-start penalty on lm_head).
    // qb (512→16384) and o_proj (16384→4096) go to CPU where NEON f32 with
    // 192 threads achieves higher aggregate bandwidth than NPU Q8 single-vector.
    let qa = dispatch_matvec(cache.attn_weight(&qa_name), x, cfg.q_lora_rank, dispatch);
    // ROUND 479: the checkpoint's declared epsilon, not a hard-coded one. Upstream applies
    // `f_norm_rms_eps` to EVERY RMS norm in the latent-attention block, including this one, and
    // GLM-5.3-Flash declares 1e-5 while this line used to hard-code 1e-6. Measured against the
    // reference verified against upstream in round 476, that choice is worth 6.095e-3 relative
    // on one token of block 3 -- four orders above the 7.124e-7 the two paths otherwise agree to.
    let qr = rms_norm(&qa, 1, cfg.q_lora_rank, cache.attn_weight(&qan_name), cfg.rms_norm_eps);
    let q = linear(&qr, 1, qr.len(), cache.attn_weight(&qb_name), nh * qhd);

    // kv_a (compressed kv + k_pe) → kv_a_norm for the new token; APPEND to cache.
    let ckv = dispatch_matvec(cache.attn_weight(&kva_name), x, kv_lora + qk_rope, dispatch);
    let comp = &ckv[..kv_lora];
    let mut k_pe_new = ckv[kv_lora..kv_lora + qk_rope].to_vec();
    // ROUND 479: see the q-latent norm above -- the file's epsilon, not a hard-coded one.
    let kv_latent_new = rms_norm(comp, 1, kv_lora, cache.attn_weight(&kvan_name), cfg.rms_norm_eps);
    rope_apply(&mut k_pe_new, qk_rope, pos, theta, conv);
    cache.layers[cache_idx].kv_latent.extend_from_slice(&kv_latent_new);
    cache.layers[cache_idx].k_pe.extend_from_slice(&k_pe_new);
    let n_kv = pos + 1;

    // split new q into per-head nope/pe, RoPE the pe parts at position `pos`.
    let mut q_nope = vec![0.0f32; nh * qk_nope];
    let mut q_pe = vec![0.0f32; nh * qk_rope];
    for hh in 0..nh {
        let src = hh * qhd;
        q_nope[hh * qk_nope..hh * qk_nope + qk_nope].copy_from_slice(&q[src..src + qk_nope]);
        let pe = &mut q_pe[hh * qk_rope..hh * qk_rope + qk_rope];
        pe.copy_from_slice(&q[src + qk_nope..src + qhd]);
        rope_apply(pe, qk_rope, pos, theta, conv);
    }

    // indexer: append the new token's idx_k, then top-k over the full cache for
    // the new query row. Inactive when n_kv <= index_topk (real-needle regime).
    let topk_used: Option<Vec<usize>> =
        indexer_decode_step(x, &qr, pos, cfg, g, layer, layer_type, prev_topk,
                           &mut cache.layers[cache_idx], &cache.attn_f32)?;

    // absorbed K/V over the FULL cache (k_b/v_b are layer-const, cached above).
    let k_b = cache.attn_weight(&kb_name);
    let v_b = cache.attn_weight(&vb_name);
    // Parallel MLA core attention: each head is independent (reads shared K/V
    // cache, writes to its own slice of `out`). With 64 heads and 192 cores,
    // each head gets ~3 cores. The absorbed-K matvec per (head, time) is
    // qk_nope × kv_lora ≈ 98K FMAs — parallelizing across heads gives 64×
    // speedup on the growing core-attention cost.
    let mut out = vec![0.0f32; nh * vhd];
    let kv_latent = &cache.layers[cache_idx].kv_latent;
    let k_pe_cache = &cache.layers[cache_idx].k_pe;
    let topk_ref = topk_used.as_ref();
    std::thread::scope(|s| {
        let out_ptr = out.as_mut_ptr() as usize;
        let out_len = out.len();
        for hh in 0..nh {
            let qn = &q_nope[hh * qk_nope..hh * qk_nope + qk_nope];
            let qp = &q_pe[hh * qk_rope..hh * qk_rope + qk_rope];
            s.spawn(move || {
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr as *mut f32, out_len)
                };
                // Precompute qkb[l] = dot(qn, k_b[h,l,:]) once per head.
                // This factorizes the absorbed-K score from O(n_kv * kv_lora * qk_nope)
                // to O(kv_lora * qk_nope) + O(n_kv * kv_lora), and reads k_b once per
                // head instead of once per (head, time).
                let kb_head = hh * qk_nope * kv_lora;
                let mut qkb = vec![0.0f32; kv_lora];
                for l in 0..kv_lora {
                    let kb_slice = &k_b[kb_head + l * qk_nope..kb_head + (l + 1) * qk_nope];
                    qkb[l] = crate::glm5_ref::dot_f32(qn, kb_slice);
                }

                let mut logits = vec![f32::NEG_INFINITY; n_kv];
                let mut maxl = f32::NEG_INFINITY;
                for t in 0..n_kv {
                    if let Some(tk) = topk_ref {
                        if !tk.contains(&t) {
                            continue;
                        }
                    }
                    let kl = &kv_latent[t * kv_lora..t * kv_lora + kv_lora];
                    let dot = crate::glm5_ref::dot_f32(kl, &qkb);
                    let kp = &k_pe_cache[t * qk_rope..t * qk_rope + qk_rope];
                    let pdot = crate::glm5_ref::dot_f32(qp, kp);
                    let sc = scale * dot + scale * pdot;
                    logits[t] = sc;
                    if sc > maxl {
                        maxl = sc;
                    }
                }
                let mut denom = 0.0f32;
                for t in 0..n_kv {
                    if logits[t] == f32::NEG_INFINITY {
                        logits[t] = 0.0;
                    } else {
                        logits[t] = (logits[t] - maxl).exp();
                        denom += logits[t];
                    }
                }
                let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };

                // Aggregate softmax-weighted latent vectors in the compressed
                // kv_lora space: agg[l] = Σ_t p_t * kl_t[l]. This reads
                // kv_latent once and v_b once per head (not once per time step).
                let mut agg = vec![0.0f32; kv_lora];
                for t in 0..n_kv {
                    let p = logits[t] * inv;
                    if p == 0.0 { continue; }
                    let kl = &kv_latent[t * kv_lora..t * kv_lora + kv_lora];
                    for l in 0..kv_lora {
                        agg[l] += p * kl[l];
                    }
                }
                let ob = hh * vhd;
                let vb_head = hh * kv_lora * vhd;
                for d in 0..vhd {
                    let vb_slice = &v_b[vb_head + d * kv_lora..vb_head + (d + 1) * kv_lora];
                    out_slice[ob + d] = crate::glm5_ref::dot_f32(&agg, vb_slice);
                }
            });
        }
    });
    let attn_out = linear(&out, 1, out.len(), cache.attn_weight(&o_name), hidden);
    Ok((attn_out, topk_used))
}

/// Indexer top-k for the single new query at `pos`, over the full cached idx_k.
/// Appends the new token's RoPE'd+normed idx_k to `kv.idx_k` (Full layers
/// recompute the key projection; Shared layers reuse `prev_topk` but STILL must
/// append their key — identical to the recompute path where the key is computed
/// every layer but the top-k selection is shared). Returns the selected
/// positions for the new query (or `None` when the indexer is inactive).
#[allow(clippy::too_many_arguments)]
fn indexer_decode_step(
    x: &[f32],
    qr: &[f32],
    pos: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    layer: usize,
    layer_type: LayerType,
    prev_topk: Option<&Vec<usize>>,
    kv: &mut LayerKv,
    weight_cache: &HashMap<String, Vec<f32>>,
) -> Result<Option<Vec<usize>>> {
    if cfg.index_topk == 0 || cfg.index_n_heads == 0 {
        return Ok(None);
    }
    let n_kv = pos + 1;
    let hd = cfg.index_head_dim;
    let hidden = cfg.hidden_size;
    let theta = cfg.rope_theta;
    let conv = cfg.rope_convention;
    let rope_dim = cfg.qk_rope_head_dim.min(hd);

    // Use cached indexer weights (populated during cache warmup) to avoid
    // re-dequanting from mmap every step. Fall back to dequant if uncached.
    let wk_name = gguf_name(layer, "indexer_wk");
    let wk_owned;
    let wk: &[f32] = if let Some(w) = weight_cache.get(&wk_name) {
        w
    } else {
        wk_owned = g.dequant_name(&wk_name)?;
        &wk_owned
    };
    let k_lin = linear(x, 1, hidden, wk, hd);
    let knw_name = gguf_name(layer, "indexer_k_norm_w");
    let knb_name = gguf_name(layer, "indexer_k_norm_b");
    let knw_owned; let knb_owned;
    let knw: &[f32] = if let Some(w) = weight_cache.get(&knw_name) { w }
        else { knw_owned = g.dequant_name(&knw_name)?; &knw_owned };
    let knb: &[f32] = if let Some(w) = weight_cache.get(&knb_name) { w }
        else { knb_owned = g.dequant_name(&knb_name)?; &knb_owned };
    let mut k_new = layer_norm(&k_lin, 1, hd, knw, knb, 1e-5);
    rope_apply(&mut k_new, rope_dim, pos, theta, conv);
    kv.idx_k.extend_from_slice(&k_new);

    // Inactive when the cache fits within top_k: dense causal (the new query
    // attends to everything). Mirrors `indexer_stream`'s `seq <= index_topk`.
    if n_kv <= cfg.index_topk {
        return Ok(None);
    }
    if let LayerType::Shared = layer_type {
        return Ok(prev_topk.cloned());
    }

    let n_heads = cfg.index_n_heads;
    // indexer q for the new token (per indexer head), RoPE'd at `pos`.
    let wqb_name = gguf_name(layer, "indexer_wq_b");
    let wqb_owned;
    let wqb: &[f32] = if let Some(w) = weight_cache.get(&wqb_name) { w }
        else { wqb_owned = g.dequant_name(&wqb_name)?; &wqb_owned };
    let mut q = linear(qr, 1, cfg.q_lora_rank, wqb, n_heads * hd);
    for hh in 0..n_heads {
        rope_apply(&mut q[hh * hd..hh * hd + hd], rope_dim, pos, theta, conv);
    }
    // per-head weights for the new query.
    let wp_name = gguf_name(layer, "indexer_weights_proj");
    let wp_owned;
    let wp: &[f32] = if let Some(w) = weight_cache.get(&wp_name) { w }
        else { wp_owned = g.dequant_name(&wp_name)?; &wp_owned };
    let mut weights = linear(x, 1, hidden, wp, n_heads);
    let wscale = (n_heads as f32).powf(-0.5) * (hd as f32).powf(-0.5);
    for v in weights.iter_mut() {
        *v *= wscale;
    }

    // score the new query against every cached idx_k (full history) and top-k.
    let mut row = vec![f32::NEG_INFINITY; n_kv];
    for t in 0..n_kv {
        let kt = &kv.idx_k[t * hd..t * hd + hd];
        let mut acc = 0.0f32;
        for hh in 0..n_heads {
            let qh = &q[hh * hd..hh * hd + hd];
            let mut dot = 0.0f32;
            for d in 0..hd {
                dot += qh[d] * kt[d];
            }
            acc += dot.max(0.0) * weights[hh];
        }
        row[t] = acc;
    }
    let mut idx: Vec<usize> = (0..n_kv).collect();
    idx.sort_by(|&a, &b| {
        row[b]
            .partial_cmp(&row[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(cfg.index_topk);
    Ok(Some(idx))
}

/// Greedy generation via the KV-cache decode loop: prefill `prompt` token-by-
/// token into the cache, then generate `n_new` tokens by argmax, each step a
/// single-row forward over the growing cache (NO O(seq²) recompute). Produces
/// the SAME argmax sequence as `generate_greedy` (the recompute oracle) — the
/// per-step math is identical, only KV storage differs.
pub fn generate_greedy_kv(
    prompt: &[usize],
    n_new: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    verbose: bool,
) -> Result<GenerateResult> {
    generate_greedy_kv_dispatched(prompt, n_new, cfg, g, verbose, None)
}

/// Like `generate_greedy_kv` but accepts an optional `KernelDispatcher` to
/// offload rms_norm and matvec to an accelerator (NPU/GPU). When `dispatch`
/// is `None`, all ops run on CPU.
/// Result of `generate_greedy_kv_dispatched`: the generated token ids and the
/// wall time spent in the prefill phase alone, so callers can report prefill
/// and decode throughput separately.
pub struct GenerateResult {
    pub tokens: Vec<usize>,
    pub prefill_secs: f64,
}

pub fn generate_greedy_kv_dispatched(
    prompt: &[usize],
    n_new: usize,
    cfg: &DefaultsGlm5,
    g: &ShardedGguf,
    verbose: bool,
    dispatch: Option<&dyn KernelDispatcher>,
) -> Result<GenerateResult> {
    assert!(!prompt.is_empty(), "generate_greedy_kv: empty prompt");
    let n_transformer = n_transformer_layers(cfg, g);
    let mut cache = Glm5KvCache::new(n_transformer);

    // prefill: stream every prompt token through the cache; the last prompt
    // token's logits give the first generated token.
    let prefill_t0 = std::time::Instant::now();
    let mut last_logits = Vec::new();
    for (i, &tok) in prompt.iter().enumerate() {
        if verbose {
            eprintln!("[gen-kv] prefill {i}/{}", prompt.len());
        }
        last_logits = decode_step(tok, cfg, g, &mut cache, dispatch)?;
        if i == 0 && !cache.attn_f32.is_empty() {
            eprintln!(
                "[glm-q8cache] {} attention planes cached, {} Q8_0 aliases registered",
                cache.attn_f32.len(),
                cache.attn_q8.len(),
            );
        }
    }
    let prefill_secs = prefill_t0.elapsed().as_secs_f64();

    let mut generated = Vec::with_capacity(n_new);
    for step in 0..n_new {
        let next = argmax(&last_logits);
        generated.push(next);
        if step + 1 == n_new {
            break;
        }
        if verbose {
            eprintln!("[gen-kv] decode {step}/{n_new}, ctx={}", cache.n_pos);
        }
        last_logits = decode_step(next, cfg, g, &mut cache, dispatch)?;
    }
    Ok(GenerateResult { tokens: generated, prefill_secs })
}

#[cfg(test)]
mod tests {

    /// ROUND 460: the control for the "in bounds and finite" defect class.
    ///
    /// `kda_o_norm.weight` sat in the checkpoint unread for sixteen rounds while
    /// both drivers passed `vec![1.0; head_dim]` in its place. Ones are a valid
    /// weight of the right length, so no shape or finiteness check could notice.
    /// What WOULD have noticed is that nothing ever asked the file for it.
    #[test]
    fn a_declared_but_unread_tensor_is_reported() {
        use std::collections::HashSet;
        // blk.0 of GLM-5.3-Flash as the file declares it, trimmed to the point.
        let declared = [
            "blk.0.attn_norm.weight",
            "blk.0.kda_q.weight",
            "blk.0.kda_o_norm.weight",
            "blk.1.kda_o_norm.weight",
            "token_embd.weight",
        ];
        // What the round-456 driver actually consumed: everything but o_norm.
        let read: HashSet<String> = ["blk.0.attn_norm.weight", "blk.0.kda_q.weight"]
            .iter()
            .map(|s| s.to_string())
            .collect();

        let got = unread_with_prefix(declared.iter().copied(), &read, "blk.0.");
        assert_eq!(got, vec!["blk.0.kda_o_norm.weight".to_string()],
            "the prefix must scope the report to ONE block and name the unread tensor");

        // A fully consumed block reports nothing -- the expected answer, so a
        // noisy instrument cannot be mistaken for a finding.
        let all: HashSet<String> = declared.iter().map(|s| s.to_string()).collect();
        assert!(unread_with_prefix(declared.iter().copied(), &all, "blk.0.").is_empty());

        // The prefix must not leak across blocks: blk.1's unread tensor is not
        // blk.0's business, or every report would accuse every other block.
        assert_eq!(unread_with_prefix(declared.iter().copied(), &read, "blk.1."),
                   vec!["blk.1.kda_o_norm.weight".to_string()]);
    }

    /// ROUND 458: the dispatch had TWO arms for THREE cases.
    ///
    /// `ds4-generate` on the real GLM-5.3-Flash checkpoint died with
    /// `tensor not found: blk.0.attn_q.weight` -- a KIMI spelling -- because
    /// `blk.0` is a linear block spelled `kda_q`, matched neither
    /// `attn_q_a.weight` (MLA) nor `attn_q.weight`, and fell into the
    /// standard-MHA arm anyway. These are the real name sets.
    #[test]
    fn a_kda_block_is_not_mistaken_for_standard_attention() {
        let has = |names: &'static [&'static str]| {
            move |s: &str| names.iter().any(|n| *n == s)
        };

        // blk.0 of GLM-5.3-Flash-Q2.gguf, as listed from the checkpoint. Note
        // what is ABSENT: there is no attn_q.weight for the old arm to load.
        let glm_kda: &[&str] = &[
            "attn_norm.weight", "kda_q.weight", "kda_k.weight", "kda_v.weight",
            "kda_q_conv.weight", "kda_f_a.weight", "kda_f_b.weight",
            "kda_dt_bias.weight", "kda_a_log.weight", "kda_beta.weight",
            "kda_g_a.weight", "kda_g_b.weight", "kda_o_norm.weight",
            "kda_output.weight", "ffn_gate.weight",
        ];
        assert!(!glm_kda.contains(&"attn_q.weight"),
                "the fixture must NOT carry attn_q.weight, or it cannot reproduce the failure");
        assert!(names_say_linear_attention(&has(glm_kda)),
                "a kda_q block must be refused, not routed into standard MHA");

        // An MLA block: carries the `_a` low-rank pair, and is implemented.
        let mla: &[&str] = &["attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight"];
        assert!(!names_say_linear_attention(&has(mla)),
                "MLA is implemented and must still dispatch");

        // Kimi K3 spells its LINEAR path `attn_q` -- indistinguishable from
        // standard MHA except by the absence of MLA's `_a`. It reached the
        // standard path and produced wrong tokens silently.
        let kimi_linear: &[&str] = &["attn_q.weight", "attn_k.weight", "ssm_a", "ssm_dt.bias"];
        assert!(names_say_linear_attention(&has(kimi_linear)),
                "Kimi's attn_q linear block was silently wrong, not working");

        // The MLA guard must win over the attn_q clause, or every MLA block
        // that also happens to carry attn_q would be refused.
        let both: &[&str] = &["attn_q.weight", "attn_q_a.weight"];
        assert!(!names_say_linear_attention(&has(both)));
    }
    use super::*;

    /// ROUND 431. The row-pair pass exists to put TWO weight streams in flight per thread, after
    /// rounds 350-352 eliminated the arithmetic, the chunk size and the thread count as causes of
    /// the attention matvec's 18 GB/s against llama.cpp's 51 GB/s over the same bytes. For that to
    /// be a scheduling change and not a numerics change, each row's value must come out BIT-EQUAL
    /// to dotting that row alone -- which holds because the pair pass keeps the same four
    /// accumulators per row, the same block order and the same final tree. Asserted exactly, not
    /// within a tolerance: a tolerance here would hide precisely the reordering this must not do.
    ///
    /// The odd-row tail matters too: a 7-row plane must take three pairs and one single.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q8_0_neon_two_row_pass_is_bit_equal_to_one_row_at_a_time() {
        const QK: usize = 32;
        const BLK: usize = 34;
        let d_in = 256;
        let nb = d_in / QK;
        let d_out = 7; // odd on purpose: exercises the trailing single-row arm
        // Deterministic, sign-varied, and with a different f16 scale per block so a swapped
        // scale would change the answer.
        let mut bytes = vec![0u8; d_out * nb * BLK];
        for r in 0..d_out {
            for b in 0..nb {
                let off = (r * nb + b) * BLK;
                // f16 bits chosen directly: a different positive normal scale per (row, block),
                // so a swapped or shared scale would change the answer. The exact magnitude is
                // irrelevant to a bit-equality test, and going through f16 BITS avoids needing an
                // f32 -> f16 converter this module does not have.
                let h: u16 = 0x2400 + ((r * nb + b) as u16) * 17;
                bytes[off..off + 2].copy_from_slice(&h.to_le_bytes());
                for q in 0..QK {
                    let v = ((r * 31 + b * 7 + q * 13) % 251) as i32 - 125;
                    bytes[off + 2 + q] = (v as i8) as u8;
                }
            }
        }
        let x: Vec<f32> = (0..d_in).map(|i| ((i % 37) as f32 - 18.0) * 0.031).collect();

        let one: Vec<f32> = (0..d_out)
            .map(|r| unsafe {
                dot_q8_0_neon(&bytes[r * nb * BLK..(r + 1) * nb * BLK], &x)
            })
            .collect();
        let mut pair = vec![0.0f32; d_out];
        let mut r = 0;
        while r + 1 < d_out {
            let (a, b) = unsafe {
                dot_q8_0_neon_x2(
                    &bytes[r * nb * BLK..(r + 1) * nb * BLK],
                    &bytes[(r + 1) * nb * BLK..(r + 2) * nb * BLK],
                    &x,
                )
            };
            pair[r] = a;
            pair[r + 1] = b;
            r += 2;
        }
        pair[r] = unsafe { dot_q8_0_neon(&bytes[r * nb * BLK..(r + 1) * nb * BLK], &x) };

        for r in 0..d_out {
            assert_eq!(
                one[r].to_bits(),
                pair[r].to_bits(),
                "row {r}: pair pass {} is not bit-equal to the single-row pass {}",
                pair[r],
                one[r]
            );
        }
        // And the values must be real work, not all zero -- a zeroed kernel would pass above.
        assert!(one.iter().any(|v| v.abs() > 1.0e-3), "test data produced no signal: {one:?}");
    }

    #[test]
    fn iq1s_grid_first_entry_is_all_minus_one() {
        // 0xffffffffffffffff cast to int8 = eight -1.
        let g = iq1s_grid_tbl();
        let bytes = g[0].to_le_bytes();
        for b in bytes {
            assert_eq!(b as i8, -1);
        }
        assert_eq!(g.len(), 2048);
    }

    #[test]
    fn iq2xxs_and_ksigns_sizes() {
        assert_eq!(iq2xxs_grid_tbl().len(), 256);
        assert_eq!(KSIGNS_IQ2XS_RAW.len(), 128);
    }

    #[test]
    fn dequant_q8_0_roundtrip_simple() {
        // one block: d=1.0 (f16 0x3c00), qs = 0,1,2,...,31
        let mut bytes = vec![0u8; 34];
        bytes[0] = 0x00;
        bytes[1] = 0x3c; // f16 1.0
        for k in 0..32 {
            bytes[2 + k] = k as u8;
        }
        let out = dequant_blocks(GgmlType::Q8_0, &bytes, 32).unwrap();
        for k in 0..32 {
            assert!((out[k] - k as f32).abs() < 1e-4);
        }
    }

    #[test]
    fn iq1s_block_dequant_runs_and_is_finite() {
        // 50-byte IQ1_S block: d=1.0, qs all 0, qh all 0 -> grid index 0 (all -1),
        // ls = 2*0+1 = 1, delta=+0.125 -> every weight = 1*( -1 + 0.125 ) = -0.875.
        let mut bytes = vec![0u8; 50];
        bytes[0] = 0x00;
        bytes[1] = 0x3c; // f16 1.0
        let out = dequant_blocks(GgmlType::IQ1_S, &bytes, 256).unwrap();
        assert_eq!(out.len(), 256);
        for v in &out {
            assert!((v - (-0.875)).abs() < 1e-4, "v={v}");
        }
    }

    #[test]
    fn q2k_block_dequant_known_values() {
        // One 84-byte Q2_K block. d = 1.0 (f16 0x3c00), dmin = 0.5 (f16 0x3800).
        // scales[0] = 0x21 -> dl = 1*(0x21 & 0xF) = 1, ml = 0.5*(0x21 >> 4) = 1.
        // qs are all zero, so every weight of the first 16-wide sub-block is
        // 1*0 - 1 = -1, and every other sub-block (scale byte 0) is 0*0 - 0 = 0.
        let mut bytes = vec![0u8; 84];
        bytes[0] = 0x21;
        bytes[80] = 0x00;
        bytes[81] = 0x3c; // d = 1.0
        bytes[82] = 0x00;
        bytes[83] = 0x38; // dmin = 0.5
        let out = dequant_blocks(GgmlType::Q2_K, &bytes, 256).unwrap();
        assert_eq!(out.len(), 256);
        for k in 0..16 {
            assert!((out[k] - (-1.0)).abs() < 1e-6, "k={k} v={}", out[k]);
        }
        for k in 16..256 {
            assert!(out[k].abs() < 1e-6, "k={k} v={}", out[k]);
        }
    }

    /// The serving path dispatches on this predicate, so the set it accepts must
    /// be the set the dequantiser actually reads — stated as an explicit boundary
    /// rather than "whatever the match happens to have".
    #[test]
    fn dequantizable_names_the_served_formats_and_refuses_the_rest() {
        for t in [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q4_0,
            GgmlType::Q8_0,
            GgmlType::MXFP4,
            GgmlType::Q2_K,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            GgmlType::IQ1_S,
            // IQ4_NL gained a reader with V4.1 Flash's combined n-gram table
            // (`per_layer_token_embd`, IQ4_NL): the serving gate widened on
            // purpose, which is what moving it out of the list below records.
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
        ] {
            assert!(dequantizable(t), "{t:?} is an arm of the dequantiser");
        }
        // Enumerated by GGUF but with no reader here. If one gains a reader this
        // fails, which is the point: the serving gate widens on purpose.
        for t in [
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_1,
            GgmlType::Q8_K,
            GgmlType::IQ2_XS,
            GgmlType::IQ3_S,
            GgmlType::IQ2_S,
        ] {
            assert!(!dequantizable(t), "{t:?} has no reader");
        }
    }

    #[test]
    fn kv_cache_helpers_basic() {
        // Glm5KvCache grows one row per layer per step; LayerKv default is empty.
        let mut c = Glm5KvCache::new(3);
        assert_eq!(c.layers.len(), 3);
        assert_eq!(c.n_pos, 0);
        for l in &c.layers {
            assert!(l.kv_latent.is_empty() && l.k_pe.is_empty() && l.idx_k.is_empty());
        }
        c.n_pos += 1;
        assert_eq!(c.n_pos, 1);
    }

    #[test]
    fn argmax_picks_first_max() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY, -1.0]), 1);
    }

    #[test]
    fn discover_shards_parses_count() {
        // non-existent paths still parse the pattern (open would fail later).
        let p = Path::new("/tmp/does-not-exist/GLM-5.2-UD-IQ1_S-00001-of-00006.gguf");
        // discover requires files to exist; just exercise the single-file branch.
        let single = Path::new("/tmp/model.gguf");
        assert_eq!(discover_shards(single).unwrap().len(), 1);
        let _ = p;
    }

    #[test]
    fn fused_q2k_dot_matches_dequant_then_dot() {
        // Build one Q2_K block (84 bytes → 256 elements) with known data.
        let mut blk = vec![0u8; 84];
        // scales[16]: low nibble = dl factor, high nibble = ml factor
        for i in 0..16 { blk[i] = ((i as u8 + 1) << 4) | (i as u8 + 1); }
        // qs[64]: incrementing pattern
        for i in 0..64 { blk[16 + i] = (i as u8).wrapping_mul(37); }
        // d = 1.0 (f16 = 0x3c00), dmin = 0.5 (f16 = 0x3800)
        blk[80] = 0x00; blk[81] = 0x3c;
        blk[82] = 0x00; blk[83] = 0x38;

        let f32_weights = dequant_q2_k(&blk);
        assert_eq!(f32_weights.len(), 256);

        // Input vector
        let x: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01 - 1.28).collect();

        // Reference: f32 dot product (f64 accumulation)
        let ref_dot: f32 = f32_weights.iter().zip(x.iter())
            .map(|(&w, &xv)| w as f64 * xv as f64)
            .sum::<f64>() as f32;

        // Fused: Q2_K dot product
        let fused_dot = dot_q2k_f32(&blk, &x);

        let rel_err = ((ref_dot - fused_dot) / ref_dot.max(1e-10)).abs();
        assert!(rel_err < 1e-4, "ref={ref_dot} fused={fused_dot} rel_err={rel_err}");
    }

    /// The raw-plane matvec must agree with dequantising the plane and summing in f64 -- the
    /// value `linear` computes from the cached f32 plane (up to its own f32 lanes). Row-parallel
    /// dispatch must not change a row's result.
    #[test]
    fn q2k_raw_matvec_matches_the_dequant_plane() {
        let (d_in, d_out) = (512usize, 9usize);
        let nb = d_in / 256;
        let mut s = 0x9E37_79B9_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut bytes = Vec::new();
        for _ in 0..d_out * nb {
            let mut b = [0u8; 84];
            for x in b.iter_mut().take(80) {
                *x = (rnd() & 0xFF) as u8;
            }
            for x in b.iter_mut().take(16) {
                // Small positive 4-bit halves so the dot stays finite.
                *x = ((rnd() % 8) as u8) | (((rnd() % 8) as u8) << 4);
            }
            b[80..82].copy_from_slice(&0x3000u16.to_le_bytes()); // d = 2^-3
            b[82..84].copy_from_slice(&0x3000u16.to_le_bytes()); // dmin = 2^-3
            bytes.extend_from_slice(&b);
        }
        let x: Vec<f32> = (0..d_in).map(|i| (i as f32 * 0.017).sin()).collect();
        let w = dequant_q2_k(&bytes);
        let want: Vec<f32> = (0..d_out)
            .map(|r| {
                w[r * d_in..(r + 1) * d_in]
                    .iter()
                    .zip(&x)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>() as f32
            })
            .collect();
        let got = matvec_q2k_raw(&bytes, &x, d_out);
        for (r, (g, wv)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - wv).abs() <= 1e-4 * wv.abs().max(1.0),
                "row {r}: raw {g} vs dequant+f64 {wv}"
            );
        }
    }

    /// Same agreement requirement for the Q8_0 raw matvec (GLM-5.3-Flash's attention weights are
    /// Q8_0, so this is the arm the attention projections actually take).
    /// ROUND 444. The int8 activation arm is the ONLY reader in this file graded on tolerance
    /// rather than bit-equality, and it must stay out of the bit-identity tests above: it
    /// quantises the ACTIVATIONS as well as reading quantised weights, which is a second lossy
    /// step the f32 arm never takes. So the assertion here is a BOUND, and naming it anything
    /// like "matches" or "is_bit_equal" would invite a later session to fold it into that
    /// family and then "fix" the resulting failure by loosening a test that is currently exact.
    ///
    /// The bound is on error relative to the output RMS, not to each element: a matvec output
    /// has near-zero elements by construction, and dividing by one of those turns a correct
    /// kernel into an apparent 27x error -- which is exactly the instrument bug round 439 hit
    /// before it had a speed number worth reporting.
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn q8_0_int8_activation_arm_stays_within_tolerance_of_the_f32_arm() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return; // no dot-product instruction on this host; the arm cannot be selected
        }
        const D_IN: usize = 512;
        const D_OUT: usize = 64;
        // Both bounds were MEASURED on this fixture (round 445), not guessed: uniform
        // 8.3592e-3 and outliers 2.6635e-2, a ratio of 3.19x that closely tracks the 3.48x
        // measured on the real blk.3.attn_output.weight. Each bound is ~2.3x its measurement.
        const UNIFORM_BOUND: f64 = 2e-2;
        const OUTLIER_BOUND: f64 = 6e-2;
        let mut seed = 0x5eed_1234u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let nb = D_IN / 32;
        let mut rows = vec![0u8; D_OUT * nb * 34];
        for b in rows.chunks_exact_mut(34) {
            // d = 1/64 as f16, a value with an exact binary representation so the scale
            // itself contributes no rounding to either arm.
            b[0..2].copy_from_slice(&0x2400u16.to_le_bytes());
            for q in &mut b[2..34] {
                *q = (next() % 255) as u8;
            }
        }
        let x: Vec<f32> = (0..D_IN)
            .map(|_| ((next() % 2001) as f32 - 1000.0) / 1000.0)
            .collect();

        let mut f32_out = vec![0.0f32; D_OUT];
        dot_rows_q8_0(&rows, nb * 34, &x, &mut f32_out);
        let (xq, xd) = quantize_activations_q8(&x);
        let mut i8_out = vec![0.0f32; D_OUT];
        dot_rows_q8_0_i8(&rows, nb * 34, &xq, &xd, &mut i8_out);

        let rms = (f32_out.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()
            / D_OUT as f64)
            .sqrt();
        assert!(rms > 0.0, "degenerate fixture: the f32 arm produced an all-zero output");
        let worst = f32_out
            .iter()
            .zip(&i8_out)
            .map(|(a, b)| ((*a - *b) as f64).abs() / rms)
            .fold(0.0f64, f64::max);
        // ROUND 445 set this bound from a measurement instead of a guess. The fixture's own
        // value is reported by the assertion message when it trips; the bound is roughly
        // double it, which catches a degraded kernel (a broken one lands at order 1) without
        // tripping on scheduling noise. The earlier 5e-2 was chosen before the realistic
        // worst case was known, and round 445 then measured that case at 4.77e-2 on real
        // weights -- i.e. the old bound had 5% of headroom against reality, which is no guard
        // at all. It was never a claim about model accuracy and must not be read as one.
        assert!(
            worst < UNIFORM_BOUND,
            "int8 arm drifted {worst:.4e} of output RMS from the f32 arm under uniform \
             activations, bound {UNIFORM_BOUND:.1e}"
        );

        // The regime that actually decides whether this arm is usable. A per-32-block amax
        // scale is set by the single largest element, so 1% of activations at 20x leaves the
        // other 31 in a handful of levels -- the documented failure mode of int8 LLM
        // quantisation. Round 445 measured 4.77e-2 of RMS here on a real Q8_0 attention
        // projection (blk.3.attn_output.weight of the local GLM-5.3-Flash checkpoint), 3.5x
        // the uniform case. This guards that ratio: a change that breaks outlier handling
        // specifically would pass the uniform assertion above and fail here.
        let x_out: Vec<f32> = x
            .iter()
            .enumerate()
            .map(|(i, v)| if i % 100 == 0 { *v * 20.0 } else { *v })
            .collect();
        let mut f32_out_o = vec![0.0f32; D_OUT];
        dot_rows_q8_0(&rows, nb * 34, &x_out, &mut f32_out_o);
        let (xq_o, xd_o) = quantize_activations_q8(&x_out);
        let mut i8_out_o = vec![0.0f32; D_OUT];
        dot_rows_q8_0_i8(&rows, nb * 34, &xq_o, &xd_o, &mut i8_out_o);
        let rms_o = (f32_out_o.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>()
            / D_OUT as f64)
            .sqrt();
        assert!(rms_o > 0.0, "degenerate fixture: the outlier arm produced an all-zero output");
        let worst_o = f32_out_o
            .iter()
            .zip(&i8_out_o)
            .map(|(a, b)| ((*a - *b) as f64).abs() / rms_o)
            .fold(0.0f64, f64::max);
        assert!(
            worst_o < OUTLIER_BOUND,
            "int8 arm drifted {worst_o:.4e} of output RMS under 1%-at-20x activation \
             outliers, bound {OUTLIER_BOUND:.1e}"
        );
    }

    /// ROUND 446. The family's contract: an in-place reader must be BIT-IDENTICAL to
    /// dequantising the row and dotting it, so switching a tensor onto the reader cannot
    /// change a single output bit. `dot_iq1s_f64`, `dot_iq2xxs_f64` and `dot_mxfp4_f64` each
    /// carry this test; `dot_q4k_f64` joins them. It is the opposite contract to the int8
    /// activation arm, which is graded on tolerance because it quantises the activations too.
    ///
    /// The reference accumulates in f64 in the same order, because that is what the reader
    /// does; the claim is about the DECODED VALUES and the order, not about f32 summation.
    #[test]
    fn dot_q4k_f64_is_bit_identical_to_decode_then_dot() {
        const D_IN: usize = 1024; // four 256-blocks
        let nb = D_IN / 256;
        let mut seed = 0xc0ff_ee11u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut row = vec![0u8; nb * 144];
        for b in row.chunks_exact_mut(144) {
            // d and dmin as f16 bit patterns with exponents that keep the products in a
            // normal range; the quantised payload is fully random, including the packed
            // 6-bit scale/min field, so q4k_get_scale_min's two branches are both exercised.
            b[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
            b[2..4].copy_from_slice(&0x3000u16.to_le_bytes());
            for v in &mut b[4..144] {
                *v = (next() % 256) as u8;
            }
        }
        let x: Vec<f32> = (0..D_IN)
            .map(|_| ((next() % 2001) as f32 - 1000.0) / 500.0)
            .collect();

        let plane = dequant_q4_k(&row);
        assert_eq!(plane.len(), D_IN);
        let mut want = 0.0f64;
        for i in 0..D_IN {
            want += (plane[i] as f64) * (x[i] as f64);
        }
        let got = dot_q4k_f64(&row, &x);
        assert_eq!(
            got.to_bits(),
            (want as f32).to_bits(),
            "dot_q4k_f64 {got:?} is not bit-identical to decode-then-dot {:?}",
            want as f32
        );
    }

    /// ROUND 446. The matvec wrapper over many rows, including the threaded path, must agree
    /// with the dequantised plane row by row -- the Q4_K counterpart of
    /// `q8_0_raw_matvec_matches_the_dequant_plane`.
    #[test]
    fn q4_k_raw_matvec_matches_the_dequant_plane() {
        const D_IN: usize = 512;
        const D_OUT: usize = 73; // not a multiple of the job count, so the tail chunk runs
        let nb = D_IN / 256;
        let row_bytes = nb * 144;
        let mut seed = 0xfeed_4c00u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut bytes = vec![0u8; D_OUT * row_bytes];
        for b in bytes.chunks_exact_mut(144) {
            b[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
            b[2..4].copy_from_slice(&0x3000u16.to_le_bytes());
            for v in &mut b[4..144] {
                *v = (next() % 256) as u8;
            }
        }
        let x: Vec<f32> = (0..D_IN)
            .map(|_| ((next() % 2001) as f32 - 1000.0) / 500.0)
            .collect();

        let got = matvec_q4_k_raw(&bytes, &x, D_OUT);
        for r in 0..D_OUT {
            let plane = dequant_q4_k(&bytes[r * row_bytes..(r + 1) * row_bytes]);
            let mut want = 0.0f64;
            for i in 0..D_IN {
                want += (plane[i] as f64) * (x[i] as f64);
            }
            assert_eq!(
                got[r].to_bits(),
                (want as f32).to_bits(),
                "row {r}: matvec_q4_k_raw disagrees with the dequantised plane"
            );
        }
    }

    #[test]
    fn q8_0_raw_matvec_matches_the_dequant_plane() {
        let (d_in, d_out) = (512usize, 9usize);
        let nb = d_in / 32;
        let mut s = 0x1234_5677u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut bytes = Vec::new();
        for _ in 0..d_out * nb {
            let mut b = [0u8; 34];
            b[0..2].copy_from_slice(&0x3000u16.to_le_bytes()); // d = 2^-3
            for x in b.iter_mut().skip(2) {
                *x = (rnd() & 0xFF) as u8;
            }
            bytes.extend_from_slice(&b);
        }
        let x: Vec<f32> = (0..d_in).map(|i| (i as f32 * 0.013).cos()).collect();
        let w = dequant_q8_0(&bytes);
        let want: Vec<f32> = (0..d_out)
            .map(|r| {
                w[r * d_in..(r + 1) * d_in]
                    .iter()
                    .zip(&x)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>() as f32
            })
            .collect();
        let got = matvec_q8_0_raw(&bytes, &x, d_out);
        for (r, (g, wv)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - wv).abs() <= 1e-4 * wv.abs().max(1.0),
                "q8_0 row {r}: raw {g} vs dequant+f64 {wv}"
            );
        }
    }

    /// The two-wave pool path must return the SAME BITS as the per-expert scope path it replaces:
    /// same `dot_q2k_f32` per row and the same SwiGLU expression, so only the scheduling changes.
    #[test]
    fn batched_q2k_moe_matches_the_per_expert_mlp() {
        let (hidden, inter, n) = (512usize, 256usize, 3usize);
        let gu_rb = (hidden / 256) * 84;
        let dn_rb = (inter / 256) * 84;
        let mut s = 0x0BAD_F00Du32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut synth = |blocks: usize| -> Vec<u8> {
            let mut v = Vec::with_capacity(blocks * 84);
            for _ in 0..blocks {
                let mut b = [0u8; 84];
                for x in b.iter_mut().take(80) {
                    *x = (rnd() & 0xFF) as u8;
                }
                for x in b.iter_mut().take(16) {
                    *x = ((rnd() % 8) as u8) | (((rnd() % 8) as u8) << 4);
                }
                b[80..82].copy_from_slice(&0x3000u16.to_le_bytes());
                b[82..84].copy_from_slice(&0x3000u16.to_le_bytes());
                v.extend_from_slice(&b);
            }
            v
        };
        let x: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.011).sin()).collect();
        let gates: Vec<Vec<u8>> = (0..n).map(|_| synth(inter * gu_rb / 84)).collect();
        let ups: Vec<Vec<u8>> = (0..n).map(|_| synth(inter * gu_rb / 84)).collect();
        let downs: Vec<Vec<u8>> = (0..n).map(|_| synth(hidden * dn_rb / 84)).collect();
        let want: Vec<Vec<f32>> = (0..n)
            .map(|e| swiglu_mlp_q2k(&x, hidden, inter, &gates[e], &ups[e], &downs[e], 4))
            .collect();
        let experts: Vec<(&[u8], &[u8], &[u8])> = (0..n)
            .map(|e| (&gates[e][..], &ups[e][..], &downs[e][..]))
            .collect();
        let (got, none) = moe_q2k_two_waves(&x, hidden, inter, &experts, None);
        assert!(none.is_none(), "no shared planes -> no shared output");
        assert_eq!(got, want, "two-wave path diverged from the per-expert scope path");
        assert!(got.iter().flatten().any(|v| *v != 0.0), "vacuous — expert output must be non-zero");

        // The shared expert rides the same two waves; its value must match swiglu_mlp_fused.
        let sh_inter = 256usize;
        let sg: Vec<f32> = (0..sh_inter * hidden).map(|i| (i as f32 * 0.0007).sin() * 0.3).collect();
        let su: Vec<f32> = (0..sh_inter * hidden).map(|i| (i as f32 * 0.0011).cos() * 0.4).collect();
        let sd: Vec<f32> = (0..hidden * sh_inter).map(|i| (i as f32 * 0.0009).sin() * 0.5).collect();
        let sp = SharedExpert::F32(SharedF32 { gate: &sg, up: &su, down: &sd, inter: sh_inter });
        let (got2, sh) = moe_q2k_two_waves(&x, hidden, inter, &experts, Some(sp));
        assert_eq!(got2, want, "shared expert must not perturb the routed experts");
        let sh_want = crate::glm5_ref::swiglu_mlp_fused(&x, hidden, sh_inter, &sg, &su, &sd);
        assert_eq!(sh.expect("shared output"), sh_want, "shared expert diverged from swiglu_mlp_fused");

        // The RAW shared expert (Q8_0 blocks read in place, round 345) must agree with the f32
        // plane path built from the same bytes.
        let mut s8 = 0x33C0_7711u32 | 1;
        let mut rnd8 = move || {
            s8 ^= s8 << 13;
            s8 ^= s8 >> 17;
            s8 ^= s8 << 5;
            s8
        };
        let mut synth8 = |rows: usize, cols: usize| -> Vec<u8> {
            let nb = rows * (cols / 32);
            let mut v = vec![0u8; nb * 34];
            for blk in 0..nb {
                v[blk * 34] = 0x00;
                v[blk * 34 + 1] = 0x30; // d = 2^-3
                for j in 0..32 {
                    v[blk * 34 + 2 + j] = (rnd8() & 0xFF) as u8;
                }
            }
            v
        };
        let rg = synth8(sh_inter, hidden);
        let ru = synth8(sh_inter, hidden);
        let rd = synth8(hidden, sh_inter);
        let raw = SharedExpert::Raw(RawShared {
            gate: (&rg, GgmlType::Q8_0),
            up: (&ru, GgmlType::Q8_0),
            down: (&rd, GgmlType::Q8_0),
            inter: sh_inter,
        });
        let (_, sh_raw) = moe_q2k_two_waves(&x, hidden, inter, &experts, Some(raw));
        let sh_raw = sh_raw.expect("raw shared output");
        let f32_ref = crate::glm5_ref::swiglu_mlp_fused(
            &x,
            hidden,
            sh_inter,
            &dequant_q8_0(&rg),
            &dequant_q8_0(&ru),
            &dequant_q8_0(&rd),
        );
        for (i, (a, b)) in sh_raw.iter().zip(&f32_ref).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 * b.abs().max(1.0),
                "raw shared row {i}: {a} vs f32 {b}"
            );
        }
    }

    /// The pooled router logits must equal the serial per-expert sums exactly.
    #[test]
    fn router_logits_match_the_serial_sums() {
        let (n_exp, hidden) = (37usize, 256usize);
        let mut s = 0x51A3_27B9u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let gate_w: Vec<f32> = (0..n_exp * hidden)
            .map(|_| (rnd() % 1000) as f32 * 0.001 - 0.5)
            .collect();
        let xs: Vec<f32> = (0..hidden).map(|i| (i as f32 * 0.031).sin()).collect();
        let got = router_logits(&gate_w, &xs, n_exp);
        for e in 0..n_exp {
            let want: f32 = xs
                .iter()
                .zip(&gate_w[e * hidden..(e + 1) * hidden])
                .map(|(a, b)| a * b)
                .sum();
            assert_eq!(got[e], want, "expert {e}");
        }
    }

    /// The NEON Q8_0 kernel must agree with the scalar lanes it replaces (`DS4_GLM_Q8_NEON=0`).
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn q8_0_neon_matches_the_scalar_lanes() {
        let d_in = 512usize;
        let nb = d_in / 32;
        let mut s = 0xC0FF_EE11u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut b = vec![0u8; nb * 34];
        for blk in 0..nb {
            b[blk * 34] = 0x00;
            b[blk * 34 + 1] = 0x30; // d = 2^-3
            for j in 0..32 {
                b[blk * 34 + 2 + j] = (rnd() & 0xFF) as u8;
            }
        }
        let x: Vec<f32> = (0..d_in).map(|i| (i as f32 * 0.019).sin()).collect();
        let scalar = dot_q8_0_row(&b, &x);
        let neon = unsafe { dot_q8_0_neon(&b, &x) };
        assert!(
            (neon - scalar).abs() <= 1e-4 * scalar.abs().max(1.0),
            "neon {neon} vs scalar {scalar}"
        );
    }

    /// One submission over several planes must equal the per-plane path, plane for plane.
    #[test]
    fn multi_plane_raw_matvec_matches_per_plane() {
        let d_in = 512usize;
        let (rows_a, rows_b) = (40usize, 24usize);
        let nb = d_in / 32;
        let mut s = 0x7E57_1234u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let mut synth = |rows: usize| -> Vec<u8> {
            let mut v = vec![0u8; rows * nb * 34];
            for blk in 0..rows * nb {
                v[blk * 34] = 0x00;
                v[blk * 34 + 1] = 0x30;
                for j in 0..32 {
                    v[blk * 34 + 2 + j] = (rnd() & 0xFF) as u8;
                }
            }
            v
        };
        let a = synth(rows_a);
        let b = synth(rows_b);
        let x: Vec<f32> = (0..d_in).map(|i| (i as f32 * 0.007).cos()).collect();
        let multi = matvec_raw_multi(
            &[(&a, GgmlType::Q8_0, rows_a), (&b, GgmlType::Q8_0, rows_b)],
            &x,
        );
        assert_eq!(multi.len(), 2);
        assert_eq!(multi[0], matvec_q8_0_raw(&a, &x, rows_a));
        assert_eq!(multi[1], matvec_q8_0_raw(&b, &x, rows_b));
    }
}

/// MXFP4 format tests, ported from antirez's `tests/test_mxfp4_dot.c` (@1f862bd).
///
/// These deliberately reuse HIS constants, HIS LCG seed and HIS golden value, so
/// agreement is cross-implementation evidence rather than us checking our own
/// arithmetic against itself.
#[cfg(test)]
mod mxfp4_tests {
    use super::{dequant_mxfp4, e8m0_to_f32};
    use crate::gguf::GgmlType;

    /// The lift that lets MXFP4 reuse the PTO backend's PROVEN Q8_0 lowering.
    ///
    /// The Ascend PTO path has no sub-byte dequant primitive — the DS4-Flash-Q2
    /// handover records Q2_K falling back to AIV scalar and IQ2_XXS needing a host
    /// precompute. MXFP4 at 4.25 bits would hit the same wall, which made it the
    /// gating unknown for the 910 port.
    ///
    /// It does not have to. Every one of the 16 FP4 code points is a HALF-INTEGER
    /// (0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6), so `value * 2` is an exact integer in
    /// [-12, 12] — comfortably int8. Folding the compensating ½ into the block
    /// scale gives
    ///
    /// ```text
    ///   dst = Σ (value*2 as i8) * (d/2) * x
    /// ```
    ///
    /// which is bit-for-bit the shape the Q8_0 matvec already lowers: si8 weights,
    /// an f32 per-element scale, `tmul`, `trowsum`. No new tile op, no on-device
    /// nibble unpack; the host does the unpack and the LUT, exactly the route
    /// already accepted for IQ2_XXS.
    ///
    /// EXACT, not approximate — hence `assert_eq` on the bits rather than a
    /// tolerance. A tolerance here would hide the very thing being claimed.
    #[test]
    fn mxfp4_folds_exactly_into_int8_times_half_scale() {
        // Every block byte pattern that matters: all 16 codes in both nibbles,
        // across a spread of exponents including the e==0 special case.
        for e in [0u8, 1, 64, 127, 128, 200, 254, 255] {
            let mut blk = vec![0u8; 17];
            blk[0] = e;
            for (j, b) in blk[1..].iter_mut().enumerate() {
                // low nibble walks the codes, high nibble walks them offset, so
                // every (low, high) pairing is exercised across the 16 bytes.
                *b = ((j as u8) & 0x0f) | ((((j as u8) + 7) & 0x0f) << 4);
            }
            let reference = dequant_mxfp4(&blk);
            let d = e8m0_to_f32(e);

            // The host-precompute the PTO kernel would be fed.
            const CODES2: [i8; 16] =
                [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
            let mut w_i8 = vec![0i8; 32];
            for (j, &q) in blk[1..].iter().enumerate() {
                w_i8[j] = CODES2[(q & 0x0f) as usize];
                w_i8[j + 16] = CODES2[(q >> 4) as usize];
            }
            let half_d = d * 0.5;

            for i in 0..32 {
                let folded = w_i8[i] as f32 * half_d;
                if folded.to_bits() == reference[i].to_bits() {
                    continue;
                }
                // The ONE permitted difference, found by this test rather than
                // assumed: code 8 is NEGATIVE zero, and `0i8 as f32 * d` yields
                // POSITIVE zero. Same value, different sign bit.
                //
                // Harmless here, and worth saying why rather than widening the
                // assertion: the kernel consumes these only through a dot product,
                // and +0 and -0 contribute identically to a sum. The sign could
                // only survive as the sign of an exactly-zero result, which cannot
                // change a logit ordering or an argmax.
                assert!(
                    folded == 0.0 && reference[i] == 0.0,
                    "e={e} i={i}: folded {folded} != reference {} and it is not the \
                     benign +-0 case — the int8 x half-scale lift is NOT exact, so \
                     MXFP4 cannot reuse the Q8_0 lowering",
                    reference[i]
                );
            }

            // What actually has to hold: the DOT is bit-identical, because that is
            // the only form the kernel computes. Signed zero cannot survive it.
            let y: Vec<f32> = (0..32).map(|k| (k as f32) * 0.37 - 5.0).collect();
            let want: f32 = reference.iter().zip(&y).map(|(a, b)| a * b).sum();
            let got: f32 = w_i8
                .iter()
                .zip(&y)
                .map(|(w, b)| *w as f32 * half_d * b)
                .sum();
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "e={e}: folded dot {got} != reference dot {want}"
            );
        }
    }

    /// A dot product built on our dequant, matching his `vec_dot_mxfp4_f32`.
    fn dot(bytes: &[u8], y: &[f32]) -> f32 {
        dequant_mxfp4(bytes)
            .iter()
            .zip(y)
            .map(|(a, b)| a * b)
            .sum()
    }

    #[test]
    fn block_layout_is_17_bytes_of_32_values() {
        assert_eq!(GgmlType::MXFP4.type_size(), 17);
        assert_eq!(GgmlType::MXFP4.block_size(), 32);
        // ggml_id is the inverse of the private from_u32; 39 is the tag antirez
        // registers in his type table ("[39] = {\"mxfp4\", 32, 17}").
        assert_eq!(GgmlType::MXFP4.ggml_id(), 39);
    }

    #[test]
    fn e8m0_matches_ldexp_with_the_zero_special_case() {
        for e in [0u8, 1, 2, 126, 127, 128, 254] {
            // his: e == 0 ? ldexpf(1, -127) : ldexpf(1, e - 127)
            let expect = if e == 0 {
                (2f64).powi(-127) as f32
            } else {
                (2f64).powi(e as i32 - 127) as f32
            };
            assert_eq!(e8m0_to_f32(e), expect, "e8m0({e})");
        }
    }

    /// His golden constant. qs = 0xf6 everywhere means low nibble 6 (+4.0) and
    /// high nibble 15 (-6.0); with e=127 (scale 1.0) and y all ones the dot is
    /// 16*(4.0) + 16*(-6.0) = -32.0. This is the test that catches a swapped or
    /// interleaved nibble order, which is the easiest thing to get wrong.
    #[test]
    fn nibble_order_gives_his_golden_minus_32() {
        let mut blk = [0u8; 17];
        blk[0] = 127;
        for b in blk[1..].iter_mut() {
            *b = 0xf6;
        }
        let y = [1.0f32; 32];
        assert_eq!(dot(&blk, &y), -32.0);
    }

    /// His `test_random_reference`: same LCG, same seed, same 100 trials, checked
    /// against an independently-derived value (half of a twice-value table times
    /// a ldexp scale) rather than against the decoder under test.
    #[test]
    fn random_blocks_match_his_independent_reference() {
        const TWICE: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
        fn reference_value(e: u8, q: u8) -> f32 {
            let scale = if e == 0 {
                (2f64).powi(-127) as f32
            } else {
                (2f64).powi(e as i32 - 127) as f32
            };
            0.5 * TWICE[q as usize] as f32 * scale
        }
        const N_BLOCK: usize = 7;
        const QK: usize = 32;
        let mut state: u32 = 0x1234_5678;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for trial in 0..100 {
            let mut blocks = vec![0u8; N_BLOCK * 17];
            for ib in 0..N_BLOCK {
                blocks[ib * 17] = (110 + next() % 35) as u8;
                for j in 0..16 {
                    blocks[ib * 17 + 1 + j] = (next() >> 24) as u8;
                }
            }
            let y: Vec<f32> = (0..N_BLOCK * QK)
                .map(|_| ((next() >> 16) as u16 as i16) as f32 / 4096.0)
                .collect();

            let got = dot(&blocks, &y);
            // The reference accumulates in f64. His C version sums it in f32 and
            // uses a 2e-6 tolerance calibrated to HIS summation order; ours walks
            // the dequantised elements in index order, and on trial 39 the two
            // f32 orderings differed by 0.5 on a sum of 143262 — 3.5e-6 relative,
            // which is ordering noise, not decode error (his golden -32.0 case
            // already pins the decode exactly). Summing the reference in f64
            // makes it the accurate side rather than a second f32 opinion.
            let mut expect = 0f64;
            for ib in 0..N_BLOCK {
                let e = blocks[ib * 17];
                for j in 0..16 {
                    let q = blocks[ib * 17 + 1 + j];
                    expect += reference_value(e, q & 0x0f) as f64 * y[ib * QK + j] as f64;
                    expect += reference_value(e, q >> 4) as f64 * y[ib * QK + j + QK / 2] as f64;
                }
            }
            let expect = expect as f32;
            // 1e-5 relative: 224 f32 additions of terms up to ~1e3 accumulate
            // worst-case n*eps ~= 2.7e-5 and typically sqrt(n)*eps ~= 1.8e-6, so
            // this bounds the ordering difference without hiding a decode fault —
            // a wrong nibble or scale is wrong by orders of magnitude, not by 1e-5.
            let tol = 1.0e-5 * 1.0f32.max(expect.abs());
            assert!(
                (got - expect).abs() <= tol,
                "trial {trial}: got {got:.9} expected {expect:.9}"
            );
        }
    }

    /// The streamed expert matvec must agree with "dequantise the whole plane,
    /// then matvec" to the BIT — it replaced that route in the routed-MoE arm,
    /// and a reduction that differs by one ULP there can change which token the
    /// model emits. Covers the two types the pinned V4.1 build stores its
    /// experts in (IQ1_S for gate/up, IQ2_XXS for down), plus a row width that
    /// is NOT a whole number of blocks, which must take the fallback and still
    /// agree.
    #[test]
    fn matvec_quant_rows_is_bit_identical_to_dequant_then_matvec() {
        // Shared-mode ENV_LOCK: both paths read DS4_MATVEC_F32_FIDELITY, and
        // this asserts they agree under whichever setting is in force.
        let _env = crate::ENV_LOCK.read().unwrap_or_else(|p| p.into_inner());
        let mut s = 0x5EED_1A2B_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        // IQ1_S and IQ2_XXS both keep their f16 block scale at offset 0, so one
        // synthesiser serves both: random payload, 0x3000 (= 0.125) as the scale.
        let mut synth = |ty: GgmlType, n_elems: usize| -> Vec<u8> {
            let (bs, ts) = (ty.block_size(), ty.type_size());
            let mut v = vec![0u8; n_elems / bs * ts];
            for b in v.iter_mut() {
                *b = (rnd() & 0xFF) as u8;
            }
            for k in 0..n_elems / bs {
                v[k * ts] = 0x00;
                v[k * ts + 1] = 0x30;
            }
            v
        };
        for (ty, d_out, d_in) in [
            (GgmlType::IQ1_S, 96usize, 512usize),
            (GgmlType::IQ2_XXS, 64, 256),
            // d_in is not a whole number of 256-element blocks, so the rows have
            // no byte range of their own: this case takes the fallback.
            (GgmlType::IQ1_S, 4, 128),
        ] {
            let bytes = synth(ty, d_out * d_in);
            let x: Vec<f32> = (0..d_in).map(|i| ((i as f32) * 0.37).sin()).collect();
            let got = super::matvec_quant_rows(ty, &bytes, &x, d_out).expect("streamed matvec");
            let plane = super::dequant_blocks(ty, &bytes, d_out * d_in).expect("dequant plane");
            let want = crate::forward::matvec_f32(&plane, &x, d_out);
            assert!(
                want.iter().any(|v| *v != 0.0),
                "{ty:?} {d_out}x{d_in}: vacuous — the reference matvec is all zero"
            );
            assert_eq!(got.len(), want.len());
            for (o, (a, b)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{ty:?} {d_out}x{d_in} row {o}: streamed {a} vs materialised {b}"
                );
            }
        }
    }

    /// The into-slice IQ1_S decoder is BIT-identical to the allocating one. That
    /// is what lets `matvec_quant_rows` reuse one buffer per job without moving a
    /// single output bit, so this pair holds up the taps as much as the streamed
    /// matvec's own bit-identity test does.
    #[test]
    fn dequant_iq1_s_into_agrees_with_the_allocating_decoder() {
        let mut s = 0xC0FF_EE11_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let nb = 5usize;
        let mut bytes = vec![0u8; nb * 50];
        for b in bytes.iter_mut() {
            *b = (rnd() & 0xFF) as u8;
        }
        // 0x3000 = 0.125 as the f16 block scale: a random d could be inf or nan,
        // and a nan would make the bit comparison below vacuously strict.
        for k in 0..nb {
            bytes[k * 50] = 0x00;
            bytes[k * 50 + 1] = 0x30;
        }
        let want = super::dequant_iq1_s(&bytes);
        assert_eq!(want.len(), nb * 256);
        assert!(
            want.iter().any(|v| *v != 0.0),
            "vacuous -- the reference decode is all zero"
        );
        let mut got = vec![0.0f32; nb * 256];
        super::dequant_iq1_s_into(&bytes, &mut got);
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "elem {i}: into-slice {a} vs allocating {b}"
            );
        }
        // A buffer shorter than the payload decodes the whole blocks that fit and
        // leaves nothing half-written: dequant_blocks_into refuses that case by
        // length, but the decoder itself must not run off the end.
        let mut short = vec![f32::NAN; 2 * 256];
        super::dequant_iq1_s_into(&bytes, &mut short);
        for (i, v) in short.iter().enumerate() {
            assert_eq!(v.to_bits(), want[i].to_bits(), "short buffer elem {i}");
        }
    }

    /// The fused IQ1_S dot is BIT-identical to decode-then-dot under the default
    /// reduction. `matvec_quant_rows` dispatches to it for IQ1_S, so this pair is
    /// what keeps the oracle taps byte-identical across that change -- and why no
    /// existing test had to be relaxed to land it.
    #[test]
    fn dot_iq1s_f64_is_bit_identical_to_decode_then_dot() {
        let mut s = 0x1234_ABCD_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let nb = 7usize;
        let mut bytes = vec![0u8; nb * 50];
        for b in bytes.iter_mut() {
            *b = (rnd() & 0xFF) as u8;
        }
        // 0x3000 = 0.125 as the f16 block scale: a random d could be inf or nan.
        for k in 0..nb {
            bytes[k * 50] = 0x00;
            bytes[k * 50 + 1] = 0x30;
        }
        let x: Vec<f32> = (0..nb * 256).map(|i| ((i as f32) * 0.11).cos()).collect();
        let plane = super::dequant_iq1_s(&bytes);
        let want = plane
            .iter()
            .zip(x.iter())
            .map(|(&w, &v)| w as f64 * v as f64)
            .sum::<f64>() as f32;
        assert!(
            want != 0.0 && want.is_finite(),
            "vacuous -- the reference dot is {want}"
        );
        let got = super::dot_iq1s_f64(&bytes, &x);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "fused {got} vs decode-then-dot {want}"
        );
    }

    /// The fused MXFP4 dot is BIT-identical to decode-then-dot under the default reduction -- the
    /// contract `matvec_quant_rows` dispatches on for every DS4 expert projection.
    #[test]
    fn dot_mxfp4_f64_is_bit_identical_to_decode_then_dot() {
        let mut s = 0x5EED_1234_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let nb = 6usize;
        let mut bytes = vec![0u8; nb * 17];
        for b in bytes.iter_mut() {
            *b = (rnd() & 0xFF) as u8;
        }
        // e8m0 120..127 = 2^-7..2^0. A random exponent can reach 255, which the decoder maps to
        // 0.0 (NaN per the OCP spec), and the comparison would be vacuous.
        for k in 0..nb {
            bytes[k * 17] = 120 + (k as u8 % 8);
        }
        let x: Vec<f32> = (0..nb * 32).map(|i| ((i as f32) * 0.07).sin()).collect();
        let plane = super::dequant_mxfp4(&bytes);
        let want = plane
            .iter()
            .zip(x.iter())
            .map(|(&w, &v)| w as f64 * v as f64)
            .sum::<f64>() as f32;
        assert!(
            want != 0.0 && want.is_finite(),
            "vacuous -- the reference dot is {want}"
        );
        let got = super::dot_mxfp4_f64(&bytes, &x);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "fused {got} vs decode-then-dot {want}"
        );
    }

    /// The NEON decode+dot reads the same blocks as the f64 arm. f32 accumulation, so a tolerance
    /// rather than bit equality; its own gate (`DS4_MXFP4_NEON`) keeps it out of the oracle taps
    /// until it has been measured end to end.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn dot_mxfp4_neon_matches_the_f64_decode() {
        let mut s = 0x0FAC_E123_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let nb = 9usize;
        let mut bytes = vec![0u8; nb * 17];
        for b in bytes.iter_mut() {
            *b = (rnd() & 0xFF) as u8;
        }
        for k in 0..nb {
            bytes[k * 17] = 118 + (k as u8 % 8);
        }
        let x: Vec<f32> = (0..nb * 32).map(|i| ((i as f32) * 0.013).sin()).collect();
        let want = super::dot_mxfp4_f64(&bytes, &x);
        let got = unsafe { super::dot_mxfp4_neon(&bytes, &x) };
        assert!(want.is_finite() && want != 0.0, "vacuous reference {want}");
        let rel = ((got - want).abs() / want.abs()) as f64;
        assert!(rel < 1e-5, "neon {got} vs f64 {want} (rel {rel:.3e})");
    }

    /// ns/element for the MXFP4 dots on the host that runs it. Gated by `DS4_RUN_MICROBENCH`
    /// rather than `#[ignore]`: this tree reserves `#[ignore]` for deferred assertions, and a
    /// timing probe reports success without asserting anything. Run it where the arm runs:
    /// `DS4_RUN_MICROBENCH=1 cargo test --release mxfp4_dot_microbench -- --nocapture`.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn mxfp4_dot_microbench() {
        if std::env::var_os("DS4_RUN_MICROBENCH").is_none() {
            return;
        }
        let nb = 128usize; // 4096 columns
        let rows = 512usize;
        let row_bytes = nb * 17;
        let mut bytes = vec![0u8; rows * row_bytes];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = if i % 17 == 0 {
                118 + ((i / 17) % 16) as u8
            } else {
                (i.wrapping_mul(37) & 0xFF) as u8
            };
        }
        let x: Vec<f32> = (0..nb * 32).map(|i| ((i as f32) * 0.017).sin()).collect();
        let reps = 20usize;
        let elems = (reps * rows * nb * 32) as f64;
        let mut sink = 0.0f32;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            for r in 0..rows {
                sink += super::dot_mxfp4_f64(&bytes[r * row_bytes..(r + 1) * row_bytes], &x);
            }
        }
        let f64_ns = t.elapsed().as_nanos() as f64 / elems;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            for r in 0..rows {
                sink +=
                    unsafe { super::dot_mxfp4_neon(&bytes[r * row_bytes..(r + 1) * row_bytes], &x) };
            }
        }
        let neon_ns = t.elapsed().as_nanos() as f64 / elems;
        eprintln!(
            "mxfp4 dot ns/element: f64 {f64_ns:.3} | neon {neon_ns:.3} | ratio {:.2}x (sink {sink:.3})",
            f64_ns / neon_ns
        );
    }

    /// The fused IQ2_XXS dot is BIT-identical to decode-then-dot under the default
    /// reduction -- the same contract `dot_iq1s_f64` carries, and the reason
    /// `matvec_quant_rows` can dispatch to it without moving an output bit. Added with
    /// the dispatch itself: the gate had been IQ1_S-only and this build stores a third of
    /// its expert tensors as IQ2_XXS.
    #[test]
    fn dot_iq2xxs_f64_is_bit_identical_to_decode_then_dot() {
        let mut s = 0x7788_1357_u32 | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s
        };
        let nb = 5usize;
        let mut bytes = vec![0u8; nb * 66];
        for b in bytes.iter_mut() {
            *b = (rnd() & 0xFF) as u8;
        }
        // 0x3000 = 0.125 as the f16 block scale, for the reason the IQ1_S test gives: a
        // random d could be inf or nan and the comparison would be vacuous.
        for k in 0..nb {
            bytes[k * 66] = 0x00;
            bytes[k * 66 + 1] = 0x30;
        }
        let x: Vec<f32> = (0..nb * 256).map(|i| ((i as f32) * 0.07).sin()).collect();
        let plane = super::dequant_iq2_xxs(&bytes);
        assert_eq!(plane.len(), nb * 256, "the decoder must fill the whole row");
        let want = plane
            .iter()
            .zip(x.iter())
            .map(|(&w, &v)| w as f64 * v as f64)
            .sum::<f64>() as f32;
        assert!(
            want != 0.0 && want.is_finite(),
            "vacuous -- the reference dot is {want}"
        );
        let got = super::dot_iq2xxs_f64(&bytes, &x);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "fused {got} vs decode-then-dot {want}"
        );
    }

    /// The shared GLM-5.3 MLA fixture: the file, its config, the first MLA layer, and that layer's
    /// nine weight planes. Returns None when DS4_GLM53_GGUF is unset, which is how both MLA
    /// comparisons stay out of the default gate -- this tree reserves `#[ignore]` for deferred
    /// assertions, so a test needing a 110 GB checkpoint is gated on naming one instead.
    ///
    /// The MLA layer is found as the first block carrying `attn_k_b`: the linear-attention blocks
    /// have no absorption tensors, so the tensor itself is the discriminator and no plan or
    /// layer-type table has to be trusted.
    struct MlaFixture {
        g: super::ShardedGguf,
        cfg: crate::glm5_ref::DefaultsGlm5,
        mla_layer: usize,
        norm_w: Vec<f32>,
        q_a: Vec<f32>,
        q_a_norm: Vec<f32>,
        q_b: Vec<f32>,
        kv_a: Vec<f32>,
        kv_a_norm: Vec<f32>,
        k_b: Vec<f32>,
        v_b: Vec<f32>,
        w_o: Vec<f32>,
        heads: usize,
        lat: usize,
    }

    fn mla_fixture() -> Option<MlaFixture> {
        let path = match std::env::var_os("DS4_GLM53_GGUF") {
            Some(p) => p,
            None => {
                eprintln!("skipped: set DS4_GLM53_GGUF to a GLM-5.3 gguf to run this comparison");
                return None;
            }
        };
        let g = super::ShardedGguf::open(std::path::Path::new(&path)).expect("open gguf");
        let cfg = crate::glm5_ref::DefaultsGlm5::from_gguf(g.meta_gguf()).expect("config");
        let mla_layer = (0..cfg.num_hidden_layers)
            .find(|b| crate::model_names::dequant_any(&g, *b, "k_b").is_ok())
            .expect("no layer carries attn_k_b, so this file has no MLA block");
        let pick = |role: &str| crate::model_names::dequant_any(&g, mla_layer, role).unwrap();
        let kv_a_norm = pick("kv_a_norm");
        let lat = kv_a_norm.len();
        Some(MlaFixture {
            norm_w: pick("norm"),
            q_a: pick("q_a"),
            q_a_norm: pick("q_a_norm"),
            q_b: pick("q_b"),
            kv_a: pick("kv_a_mqa"),
            k_b: pick("k_b"),
            v_b: pick("v_b"),
            w_o: pick("output"),
            heads: crate::mla_block::mla_head_count(&g.meta_gguf().meta)
                .expect("the file must declare attention.head_count"),
            kv_a_norm,
            lat,
            mla_layer,
            cfg,
            g,
        })
    }




    /// ROUND 485: THE RECOMPUTE ORACLE AGREES WITH THE SERVE PATH, on a whole GLM forward.
    ///
    /// `generate_greedy` (whole-sequence recompute, no cache) and `generate_greedy_kv` (the serve
    /// path, prefill by stepping) claim in their own docs to produce the SAME argmax sequence. For
    /// a linear-attention model that claim was untestable before this round: the recompute path
    /// refused 34 of GLM-5.3-Flash's 46 blocks. This runs both and compares.
    ///
    /// VERY slow -- the recompute forward dequantises every block's planes on every call, with no
    /// cache by design -- so it is gated on its own variable rather than on the others.
    #[test]
    fn the_recompute_oracle_agrees_with_the_serve_path() {
        let Some(path) = std::env::var_os("DS4_GLM53_ORACLE_GGUF") else {
            eprintln!("skipped: set DS4_GLM53_ORACLE_GGUF to run the whole-model recompute oracle");
            return;
        };
        let g = super::ShardedGguf::open(std::path::Path::new(&path)).expect("open gguf");
        let cfg = crate::glm5_ref::DefaultsGlm5::from_gguf(g.meta_gguf()).expect("config");
        let prompt = [1usize, 5533];

        let t_kv = std::time::Instant::now();
        let served = super::generate_greedy_kv(&prompt, 1, &cfg, &g, false).expect("serve path");
        let kv_secs = t_kv.elapsed().as_secs_f64();

        let t_or = std::time::Instant::now();
        let oracle = super::generate_greedy(&prompt, 1, &cfg, &g, false).expect("recompute oracle");
        let or_secs = t_or.elapsed().as_secs_f64();

        eprintln!(
            "round 485: serve {:?} in {kv_secs:.1}s, recompute oracle {oracle:?} in {or_secs:.1}s",
            served.tokens
        );
        assert_eq!(
            oracle, served.tokens,
            "the recompute oracle and the serve path disagree on the first generated token"
        );
    }

    /// ROUND 485: THE TWO ARMS MUST AGREE -- recompute against stepping.
    ///
    /// The engine now has two ways to run a linear-attention block: `kda_stream`, which takes the
    /// whole prefix with a fresh state and owns its dequantised planes, and `kda_decode_step`,
    /// which takes one token at a time and reads planes cached by name. They differ in where the
    /// bytes come from and in nothing else -- that is the invariant `KDA_ROLES` and `kda_widths`
    /// exist to hold -- so N steps of one must equal one call of the other.
    ///
    /// This is the cheap form of the check the whole-model oracle would make. `generate_greedy`
    /// (recompute) and `generate_greedy_kv` (the serve path) claim in their own docs to produce the
    /// same argmax sequence, and for a linear-attention model that claim was UNTESTABLE until this
    /// round, because the recompute path refused those blocks. Doing it on ONE block costs 1/46th
    /// of a GLM forward and removes the MoE from the comparison.
    #[test]
    fn the_cacheless_prefill_arm_equals_the_cached_decode_arm_over_a_prefix() {
        let Some(path) = std::env::var_os("DS4_GLM53_GGUF") else {
            eprintln!("skipped: set DS4_GLM53_GGUF to a GLM-5.3 gguf to run this comparison");
            return;
        };
        let g = super::ShardedGguf::open(std::path::Path::new(&path)).expect("open gguf");
        let cfg = crate::glm5_ref::DefaultsGlm5::from_gguf(g.meta_gguf()).expect("config");
        let d = cfg.hidden_size;
        let Some(layer) = (0..cfg.num_hidden_layers)
            .find(|b| crate::model_names::dequant_any(&g, *b, "q_conv").is_ok())
        else {
            eprintln!("skipped: this file carries no linear-attention block");
            return;
        };

        const N: usize = 4;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / 8_388_608.0) - 1.0
        };
        // One flat [seq x hidden] stream, exactly the shape the cacheless forward holds.
        let flat: Vec<f32> = (0..N * d).map(|_| next()).collect();

        let streamed = super::kda_stream(&flat, N, &cfg, &g, layer).expect("kda_stream");
        assert_eq!(streamed.len(), N * d, "the stream arm must return one row per token");

        let mut cache = super::Glm5KvCache::new(cfg.num_hidden_layers);
        let mut worst = 0.0f64;
        for s in 0..N {
            let row = super::kda_decode_step(&flat[s * d..s * d + d], &cfg, &g, layer, &mut cache, None)
                .expect("decode step");
            for (i, (a, b)) in row.iter().zip(streamed[s * d..s * d + d].iter()).enumerate() {
                let rel = (*a as f64 - *b as f64).abs() / ((*b as f64).abs().max(1e-3));
                if rel > worst { worst = rel; }
                assert!(
                    rel < 1e-5,
                    "token {s} channel {i}: stepped {a} vs streamed {b} (rel {rel:.3e})"
                );
            }
        }
        eprintln!("round 485: stepped vs streamed over {N} tokens, worst relative {worst:.3e}");
    }

    /// ROUND 485: THE SERVE PATH RUNS A MULTI-TOKEN PROMPT.
    ///
    /// `generate_greedy_kv` is what `controller::serve` and `ds4_generate` call, and its prefill is
    /// a LOOP OF `decode_step` rather than the whole-sequence forward -- which means round 484's
    /// decode wiring already made a real prompt work, and the thing round 485 restored was the
    /// ORACLE that can check it, not the capability. This test is what establishes that claim
    /// rather than leaving it as a reading of the call graph.
    ///
    /// Slow on purpose: it is a whole-model run, env-gated, and prints its own timings.
    #[test]
    fn the_serve_path_generates_from_a_multi_token_prompt() {
        let Some(path) = std::env::var_os("DS4_GLM53_SERVE_GGUF") else {
            eprintln!("skipped: set DS4_GLM53_SERVE_GGUF to run the whole-model serve path");
            return;
        };
        let g = super::ShardedGguf::open(std::path::Path::new(&path)).expect("open gguf");
        let cfg = crate::glm5_ref::DefaultsGlm5::from_gguf(g.meta_gguf()).expect("config");
        let t0 = std::time::Instant::now();
        let out = super::generate_greedy_kv(&[1, 5533], 2, &cfg, &g, false).expect("serve path");
        eprintln!(
            "round 485: serve path generated {:?} from a 2-token prompt in {:.1}s (prefill {:.1}s)",
            out.tokens,
            t0.elapsed().as_secs_f64(),
            out.prefill_secs
        );
        assert_eq!(out.tokens.len(), 2, "two tokens were asked for");
        assert!(
            out.tokens.iter().all(|&t| t < cfg.vocab_size),
            "a generated id is outside the vocabulary"
        );
        assert!(out.prefill_secs > 0.0, "the prefill phase must be timed");
    }

    /// ROUND 484: THE WIRED DECODE STEP IS THE LIFTED ASSEMBLY, STEPPED.
    ///
    /// This is a WIRING test, not an arithmetic one, and the distinction matters. The arithmetic of
    /// `kda_n` was checked against an oracle component by component in rounds 454-456 and 465, and
    /// round 482 proved that stepping it one token at a time equals one call over the whole
    /// sequence to 1e-12. What is NEW here is the plumbing: a state carried per layer in
    /// [`Glm5KvCache`], roles resolved to this checkpoint's tensor names, and widths derived from
    /// tensors rather than assumed. Each of those can be wrong in a way the arithmetic cannot
    /// catch -- a state shared between layers, a state rebuilt every step, a role resolved to the
    /// wrong plane -- and each would show up here as a mismatch.
    ///
    /// So the positive assertion is near-tautological by construction, and the NEGATIVE CONTROL is
    /// what carries the test: dropping the state between steps must make the rows disagree. If it
    /// does not, the recurrence is not being carried and the positive result means nothing.
    #[test]
    fn the_wired_kda_decode_step_equals_the_lifted_assembly_over_a_prefix() {
        let Some(path) = std::env::var_os("DS4_GLM53_GGUF") else {
            eprintln!("skipped: set DS4_GLM53_GGUF to a GLM-5.3 gguf to run this comparison");
            return;
        };
        let g = super::ShardedGguf::open(std::path::Path::new(&path)).expect("open gguf");
        let cfg = crate::glm5_ref::DefaultsGlm5::from_gguf(g.meta_gguf()).expect("config");
        let d = cfg.hidden_size;
        // The first LINEAR-attention block: it has the conv taps that an MLA block has not.
        let Some(layer) = (0..cfg.num_hidden_layers)
            .find(|b| crate::model_names::dequant_any(&g, *b, "q_conv").is_ok())
        else {
            eprintln!("skipped: this file carries no linear-attention block");
            return;
        };

        // Four deterministic hidden states, same scale as a real residual stream.
        const N: usize = 4;
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / 8_388_608.0) - 1.0
        };
        let xs: Vec<Vec<f32>> = (0..N).map(|_| (0..d).map(|_| next()).collect()).collect();

        // THE WIRED PATH: one cache, four steps, state carried between them.
        let mut cache = super::Glm5KvCache::new(cfg.num_hidden_layers);
        let wired: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| super::kda_decode_step(x, &cfg, &g, layer, &mut cache, None).expect("decode step"))
            .collect();
        assert!(cache.kda[layer].is_some(), "the step must leave its state in the cache");

        // THE LIFTED PATH: the same weights, one call, one fresh state.
        let pick = |role: &str| crate::model_names::dequant_any(&g, layer, role).unwrap();
        let o_norm = pick("o_norm");
        let q = pick("q");
        let head_dim = o_norm.len();
        let heads = q.len() / (d * head_dim);
        let a_log: Vec<f32> =
            crate::model_names::load_a_log(&g, layer, heads).unwrap().iter().map(|v| *v as f32).collect();
        let glb = g.meta_gguf().meta.iter()
            .find(|(k, _)| k.ends_with("linear_attention.gate_lower_bound"))
            .and_then(|(_, v)| match v {
                crate::gguf::MetaValue::F32(x) => Some(*x as f64),
                _ => None,
            });
        let (ga, gb, gdirect);
        let out_gate = match crate::model_names::dequant_any(&g, layer, "g") {
            Ok(w) => {
                gdirect = w;
                crate::kda_block::KdaOutGate::Direct(&gdirect)
            }
            Err(_) => {
                ga = pick("g_a");
                gb = pick("g_b");
                crate::kda_block::KdaOutGate::LowRank { a: &ga, b: &gb }
            }
        };
        let (nw, kk, vv, qc, kc, vc, dtb, bet, fa, fb, outw) = (
            pick("norm"), pick("k"), pick("v"), pick("q_conv"), pick("k_conv"), pick("v_conv"),
            pick("dt_bias"), pick("beta"), pick("f_a"), pick("f_b"), pick("output"),
        );
        let kw = crate::kda_block::KdaWeights {
            attn_norm: &nw, q: &q, k: &kk, v: &vv,
            q_conv: &qc, k_conv: &kc, v_conv: &vc,
            a_log: &a_log, dt_bias: &dtb, beta: &bet, f_a: &fa, f_b: &fb,
            o_norm: &o_norm, out_gate, output: &outw,
        };
        let xs64: Vec<Vec<f64>> =
            xs.iter().map(|x| x.iter().map(|v| *v as f64).collect()).collect();
        let lifted = crate::kda_block::kda_n(
            &kw, &xs64, heads, head_dim, d, cfg.rms_norm_eps as f64, glb,
            &mut crate::kda_block::KdaState::new(heads, head_dim),
            None,
        );

        // The wired path rounds to f32 on the way out, so this is an f32-rounding tolerance, not
        // an f64 one. Relative, because a residual row's scale is not 1.
        let mut worst = 0.0f64;
        for (t, (w, l)) in wired.iter().zip(lifted.iter()).enumerate() {
            assert_eq!(w.len(), d, "row {t} is not hidden-wide");
            for (i, (a, b)) in w.iter().zip(l.iter()).enumerate() {
                let rel = (*a as f64 - *b).abs() / (b.abs().max(1e-3));
                if rel > worst { worst = rel; }
                assert!(
                    rel < 1e-5,
                    "row {t} channel {i}: wired {a} vs lifted {b} (rel {rel:.3e})"
                );
            }
        }
        eprintln!("round 484: wired vs lifted over {N} steps, worst relative {worst:.3e}");

        // NEGATIVE CONTROL: drop the state between steps and the rows must MOVE. Without this,
        // a step that silently rebuilt its state every token would pass the assertion above for
        // row 0 and be wrong for every row after it.
        let mut fresh = super::Glm5KvCache::new(cfg.num_hidden_layers);
        let mut moved = 0.0f64;
        for (t, x) in xs.iter().enumerate() {
            fresh.kda[layer] = None;
            let row = super::kda_decode_step(x, &cfg, &g, layer, &mut fresh, None).expect("decode step");
            if t > 0 {
                for (a, b) in row.iter().zip(wired[t].iter()) {
                    let rel = (*a as f64 - *b as f64).abs() / ((*b as f64).abs().max(1e-3));
                    if rel > moved { moved = rel; }
                }
            }
        }
        assert!(
            moved > 1e-4,
            "dropping the recurrence state changed nothing (worst {moved:.3e}) -- the state is not being carried"
        );
        eprintln!("round 484: negative control moved {moved:.3e}");
    }

    /// ROUND 480: THE SAME TWO PATHS, OVER A PREFIX.
    ///
    /// At one position a softmax over one key is exactly 1.0, so the sibling test below reaches
    /// only the three RMS norms, the kv projection and the output projection. Everything that makes
    /// attention attention -- the query chain, the scale, the absorbed-K scoring, the softmax and
    /// the aggregation over keys -- is unreachable there. This drives N positions through the decode
    /// step over one prefix, growing its cache exactly as decoding does, and compares EVERY row
    /// against `mla_n` over the same prefix. `mla_attend` is causal (position t attends to 0..=t),
    /// so row t of the reference is the row the decode step produces at position t.
    ///
    /// The two bracket the same algebra DIFFERENTLY, which is what makes this worth running:
    /// production precomputes `qkb[l] = dot(q_nope, k_b[h, l, :])` once per head and then takes
    /// `dot(latent_t, qkb)` per key, while the reference materialises `absorb_k` per token and then
    /// dots. Agreement is evidence about the algebra, not about one shared implementation.
    #[test]
    fn the_mla_decode_step_agrees_with_the_verified_reference_over_a_prefix() {
        let Some(f) = mla_fixture() else { return; };
        let MlaFixture { g, cfg, mla_layer, norm_w, q_a, q_a_norm, q_b, kv_a, kv_a_norm, k_b, v_b, w_o, heads, lat } = f;
        let d = cfg.hidden_size;
        const N: usize = 12;
        let eps = cfg.rms_norm_eps as f64;
        let norm_f64: Vec<f64> = norm_w.iter().map(|v| *v as f64).collect();
        let ones_d = vec![1.0f64; d];

        // N deterministic tokens, each drawn away from unit RMS so the leading norm has work to do,
        // and each DIFFERENT from the others so the softmax is not uniform -- a uniform softmax
        // would make the scale and the scoring unreachable all over again.
        let xs: Vec<Vec<f64>> = (0..N)
            .map(|t| (0..d).map(|i| ((((t * d) + i) as f64) * 0.013).sin() * 2.5).collect())
            .collect();

        let weights = crate::mla_block::MlaWeights {
            attn_norm: &norm_w, q_a: &q_a, q_a_norm: &q_a_norm, q_b: &q_b,
            kv_a_mqa: &kv_a, kv_a_norm: &kv_a_norm, k_b: &k_b, v_b: &v_b, output: &w_o,
        };
        let want = crate::mla_block::mla_n(&weights, &xs, heads, lat, d, eps);
        assert_eq!(want.len(), N, "the reference returned {} rows not {N}", want.len());

        let mut cache = super::Glm5KvCache::new(cfg.num_hidden_layers);
        let (mut worst, mut worst_at) = (0.0f64, 0usize);
        for t in 0..N {
            // The decode step takes an ALREADY-NORMED state (see the sibling test); the reference
            // norms internally, so both must compute from the same xin.
            let xin: Vec<f32> = crate::kda_block::gated_rms_norm(&xs[t], &norm_f64, &ones_d, eps)
                .iter()
                .map(|v| *v as f32)
                .collect();
            let (got, topk) = super::attention_decode_step(
                &xin, t, &cfg, &g, mla_layer, crate::glm5_ref::LayerType::Full, None, &mut cache, None,
            )
            .expect("the decode step must run");
            assert_eq!(got.len(), d, "row {t} is {} wide not {d}", got.len());
            // The indexer must stay out of this. `mla_n` models DENSE causal attention, so a
            // restricted key set would make the two sides different functions and the comparison
            // meaningless rather than failing.
            let restricted = topk.as_ref().map(|v| v.len());
            assert!(
                restricted.is_none(),
                "row {t}: the indexer restricted attention to {restricted:?} keys, which mla_n does not model"
            );
            let mag = want[t].iter().map(|v| v.abs()).fold(1e-12f64, f64::max);
            let rel = got
                .iter()
                .zip(&want[t])
                .map(|(p, q)| (*p as f64 - q).abs())
                .fold(0.0f64, f64::max)
                / mag;
            eprintln!("  row {t} ({} keys): rel {rel:.3e}", t + 1);
            if rel > worst {
                worst = rel;
                worst_at = t;
            }
        }
        assert!(
            worst < 1e-4,
            "the decode step and the reference verified against upstream diverge by {worst:.3e} \
             relative at row {worst_at} of {N}, where the query chain, the attention scale, the \
             absorbed-K scoring and the softmax over several keys are ALL reachable -- unlike the \
             one-token case, which agrees to 6.9e-7"
        );
    }

    /// ROUND 478: THE PATH THAT RUNS, AGAINST THE PATH THAT IS VERIFIED.
    ///
    /// Round 476 verified `mla_block::mla_n` against upstream's own composition from x to y, and
    /// round 477 made it the only MLA reference path. Nothing had ever checked the DECODE STEP
    /// THAT ACTUALLY RUNS against it. Round 475 showed why the direction matters: there production
    /// was right and the reference was wrong, and nothing would have said so had it been the other
    /// way round.
    ///
    /// At a single position softmax over one key is exactly 1.0, so the query path, the attention
    /// scale and rope are all unreachable here by construction. What this compares is the three
    /// RMS norms, the kv projection and the output projection.
    ///
    /// It also MEASURES the eps divergence rather than arguing about it: the reference is run twice,
    /// once with the checkpoint's own `attention.layer_norm_rms_epsilon` and once with the 1e-6 this
    /// file hard-codes, so the output says whether eps explains any gap.
    ///
    /// ROUND 479 SETTLED IT, AND THE HISTORY IS WORTH KEEPING. Round 478 reported this assertion
    /// failing at 8.2e-2 and left it failing. That gap was THIS COMPARISON'S OWN ERROR: the decode
    /// step takes an already-normed hidden state and `mla_n` norms internally, and round 478 fed
    /// the raw state to both. Corrected, the two agree to 6.947e-7 at the checkpoint's declared
    /// epsilon. The wrong story fit well because the skipped norm's weights are near unity and the
    /// latent is renormalised downstream, which leaves only a small rotation -- so a near-parallel,
    /// equal-magnitude, few-elements-wrong output is NOT evidence of a defect in this block.
    ///
    /// The epsilon measurement did survive: at the 1e-6 this file used to hard-code the gap is
    /// 6.059e-3, four orders worse, which is why `attention_decode_step` now reads
    /// `cfg.rms_norm_eps`. The diagnostics below are kept as regression guards, not as a bisection.
    ///
    /// Gated by an env var rather than `#[ignore]`, which this tree reserves for deferred assertions:
    /// `DS4_GLM53_GGUF=/path/to/GLM-5.3-Flash-Q2.gguf cargo test --release mla_decode_step -- --nocapture`
    #[test]
    fn the_mla_decode_step_agrees_with_the_verified_reference_at_one_token() {
        let Some(f) = mla_fixture() else { return; };
        let MlaFixture { g, cfg, mla_layer, norm_w, q_a, q_a_norm, q_b, kv_a, kv_a_norm, k_b, v_b, w_o, heads, lat } = f;
        let d = cfg.hidden_size;

        // One deterministic token. The scale is deliberately away from unit RMS so the leading
        // norm has work to do -- the same reason the round-476 oracle draws its input at 3.7.
        let x32: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.013).sin() * 2.5).collect();
        let x64: Vec<f64> = x32.iter().map(|v| *v as f64).collect();

        // ROUND 479: THE DECODE STEP TAKES AN ALREADY-NORMED HIDDEN STATE. Its caller applies
        // `input_layernorm` itself (glm5_stream.rs:4125 and :4171) and hands the result in, so the
        // function never touches `attn_norm`. `mla_n` takes the RAW state and norms it internally.
        // Round 478 fed the raw state to BOTH and reported an 8.2e-2 divergence; that gap was this
        // comparison's own error, not a defect in either path. Production gets the normed state
        // here and the reference gets the raw one, so both compute from the same `xin`.
        let mut cache = super::Glm5KvCache::new(cfg.num_hidden_layers);
        let norm_f64: Vec<f64> = norm_w.iter().map(|v| *v as f64).collect();
        let xin_for_prod: Vec<f32> = crate::kda_block::gated_rms_norm(
            &x32.iter().map(|v| *v as f64).collect::<Vec<f64>>(), &norm_f64, &vec![1.0f64; d], cfg.rms_norm_eps as f64,
        ).iter().map(|v| *v as f32).collect();
        let (got, _) = super::attention_decode_step(
            &xin_for_prod, 0, &cfg, &g, mla_layer, crate::glm5_ref::LayerType::Full, None, &mut cache, None,
        )
        .expect("the decode step must run");

        let weights = crate::mla_block::MlaWeights {
            attn_norm: &norm_w, q_a: &q_a, q_a_norm: &q_a_norm, q_b: &q_b,
            kv_a_mqa: &kv_a, kv_a_norm: &kv_a_norm, k_b: &k_b, v_b: &v_b, output: &w_o,
        };
        let xs = vec![x64];
        let rel = |want: &[f64]| -> f64 {
            let mag = want.iter().map(|v| v.abs()).fold(1e-12f64, f64::max);
            got.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0f64, f64::max) / mag
        };
        let with_file_eps = crate::mla_block::mla_n(&weights, &xs, heads, lat, d, cfg.rms_norm_eps as f64);
        let with_hardcoded = crate::mla_block::mla_n(&weights, &xs, heads, lat, d, 1e-6);
        let r_file = rel(&with_file_eps[0]);
        let r_hard = rel(&with_hardcoded[0]);
        eprintln!(
            "mla layer {mla_layer}: decode step vs reference -- file eps {:.3e} -> rel {r_file:.3e}; \
             hard-coded 1e-6 -> rel {r_hard:.3e}",
            cfg.rms_norm_eps
        );

        // --- ROUND 478 BISECTION, printed rather than asserted ---
        // (1) WEIGHTS OR ARITHMETIC? Rebuild the reference from PRODUCTION'S OWN buffers. If the
        //     gap stays, the two disagree on the computation, not on what they dequantised.
        let pw = |n: &str| -> Vec<f32> { super::attn_weight_cow(&cache, &g, n).into_owned() };
        let p_norm = pw(&super::gguf_name(mla_layer, "input_layernorm"));
        let p_qa = pw(&super::gguf_name(mla_layer, "q_a_proj"));
        let p_qan = pw(&super::gguf_name(mla_layer, "q_a_layernorm"));
        let p_qb = pw(&super::gguf_name(mla_layer, "q_b_proj"));
        let p_kva = pw(&super::gguf_name(mla_layer, "kv_a_proj_with_mqa"));
        let p_kvan = pw(&super::gguf_name(mla_layer, "kv_a_layernorm"));
        let p_kb = pw(&super::gguf_name(mla_layer, "k_b"));
        let p_vb = pw(&super::gguf_name(mla_layer, "v_b"));
        let p_o = pw(&super::gguf_name(mla_layer, "o_proj"));
        let same = |a: &[f32], b: &[f32]| -> bool { a.len() == b.len() && a == b };
        eprintln!(
            "  weight buffers identical? norm={} q_a={} q_a_norm={} q_b={} kv_a={} kv_a_norm={} k_b={} v_b={} o={}",
            same(&p_norm, &norm_w), same(&p_qa, &q_a), same(&p_qan, &q_a_norm), same(&p_qb, &q_b),
            same(&p_kva, &kv_a), same(&p_kvan, &kv_a_norm), same(&p_kb, &k_b), same(&p_vb, &v_b),
            same(&p_o, &w_o)
        );
        let pweights = crate::mla_block::MlaWeights {
            attn_norm: &p_norm, q_a: &p_qa, q_a_norm: &p_qan, q_b: &p_qb,
            kv_a_mqa: &p_kva, kv_a_norm: &p_kvan, k_b: &p_kb, v_b: &p_vb, output: &p_o,
        };
        let from_prod_weights = crate::mla_block::mla_n(&pweights, &xs, heads, lat, d, 1e-6);
        eprintln!("  reference on PRODUCTION'S weights -> rel {:.3e}", rel(&from_prod_weights[0]));

        // (2) SCALE OR DIRECTION? A near-parallel pair with a magnitude ratio points at a norm or a
        //     scale; a direction change points at a layout. Round 466's trap was a layout.
        let r0 = &with_hardcoded[0];
        let dot: f64 = got.iter().zip(r0).map(|(a, b)| *a as f64 * b).sum();
        let ng: f64 = got.iter().map(|a| (*a as f64) * (*a as f64)).sum::<f64>().sqrt();
        let nr: f64 = r0.iter().map(|b| b * b).sum::<f64>().sqrt();
        eprintln!("  cosine {:.6}  |prod|/|ref| {:.6}", dot / (ng * nr), ng / nr);

        // (3) IS IT v_b's LAYOUT? Round 466 established that k_b and v_b are stored TRANSPOSED
        //     against each other, so reading one with the other's formula is the known trap. Read
        //     v_b in k_b's column-major-within-head order and see whether THAT matches production.
        let hd = k_b.len() / (lat * heads);
        let xin = crate::kda_block::gated_rms_norm(&xs[0], &norm_w.iter().map(|v| *v as f64).collect::<Vec<_>>(), &vec![1.0f64; d], 1e-6);
        let kva_raw: Vec<f64> = (0..lat).map(|r| (0..d).map(|c| kv_a[r * d + c] as f64 * xin[c]).sum()).collect();
        let latent = crate::kda_block::gated_rms_norm(&kva_raw, &kv_a_norm.iter().map(|v| *v as f64).collect::<Vec<_>>(), &vec![1.0f64; lat], 1e-6);
        let mut v_swapped = vec![0.0f64; heads * hd];
        for h in 0..heads {
            for r in 0..hd {
                v_swapped[h * hd + r] = (0..lat).map(|c| v_b[h * hd * lat + c * hd + r] as f64 * latent[c]).sum();
            }
        }
        let y_swapped = crate::mla_block::output_projection(&w_o, &v_swapped, d);
        eprintln!("  reference with v_b read in k_b's layout -> rel {:.3e}", rel(&y_swapped));


        // (4) WHICH STAGE? Replicate production's OWN primitives for the latent -- its f32 matvec
        //     and its f32 rms_norm -- and compare against the reference's f64 latent. A small
        //     relative gap here localises the divergence to f32 accumulation over a 4096-term dot
        //     on Q2_K-dequantised weights; a structural gap means something else entirely.
        let p_xin = super::rms_norm(&x32, 1, d, &p_norm, 1e-6);
        let p_ckv = super::dispatch_matvec(&p_kva, &p_xin, lat, None);
        let p_latent = super::rms_norm(&p_ckv[..lat], 1, lat, &p_kvan, 1e-6);
        let relv = |a: &[f32], b: &[f64]| -> f64 {
            let mag = b.iter().map(|v| v.abs()).fold(1e-12f64, f64::max);
            a.iter().zip(b).map(|(p, q)| (*p as f64 - q).abs()).fold(0.0f64, f64::max) / mag
        };
        let xin_ref = crate::kda_block::gated_rms_norm(&xs[0], &norm_w.iter().map(|v| *v as f64).collect::<Vec<_>>(), &vec![1.0f64; d], 1e-6);
        eprintln!(
            "  stage gaps (f32 production primitive vs f64 reference): xin {:.3e}  latent {:.3e}",
            relv(&p_xin, &xin_ref), relv(&p_latent, &latent)
        );


        // (5) THE REMAINING TWO STAGES. The latent agrees to f32 precision, so what is left at one
        //     token is v_b applied to it and the output projection. The output projection is a
        //     16384-term f32 dot per output -- by far the longest contraction in the block -- so
        //     this feeds the REFERENCE's own v through production's own matvec and compares against
        //     the reference's f64 projection. If the gap lands at the same 8e-2, the divergence is
        //     the f32 contraction in the output projection and nothing structural.
        let v_ref = crate::mla_block::absorb_v(&v_b, &latent, heads, lat);
        let v_ref32: Vec<f32> = v_ref.iter().map(|v| *v as f32).collect();
        let o_prod = super::dispatch_matvec(&p_o, &v_ref32, d, None);
        let y_ref = crate::mla_block::output_projection(&w_o, &v_ref, d);
        eprintln!(
            "  v width {} ; o_proj: production matvec on the reference's v vs f64 projection -> rel {:.3e}",
            v_ref.len(), relv(&o_prod, &y_ref)
        );
        eprintln!("  and that f64 projection vs the DECODE STEP -> rel {:.3e}", rel(&y_ref));


        // (6) The widths, from the config and from the tensors, so a future divergence between the
        //     two derivations is visible rather than inferred. Round 479 needed this: v_head_dim
        //     falls back to a HARD-CODED 256 when attention.value_length_mla is absent, which it is
        //     on this checkpoint -- right only by coincidence.
        let nh = cfg.num_attention_heads;
        let qk_nope = cfg.qk_nope_head_dim;
        let vhd = cfg.v_head_dim;
        let kv_lora = cfg.kv_lora_rank;
        eprintln!(
            "  cfg: nh={nh} qk_nope={qk_nope} qk_rope={} vhd={vhd} kv_lora={kv_lora} q_lora={} | derived from tensors: heads={heads} lat={lat} hd={hd}",
            cfg.qk_rope_head_dim, cfg.q_lora_rank
        );
        assert_eq!(got.len(), d, "the decode step returned {} values not {d}", got.len());

        // f32 production against an f64 reference over four matmuls and three norms: 1e-4 is slack,
        // and anything above it is a real disagreement rather than precision.
        let best = r_file.min(r_hard);
        assert!(
            best < 1e-4,
            "the MLA decode step disagrees with the reference verified against upstream in round \
             476 by {best:.3e} relative at ONE token, where the query, the attention scale and rope \
             are all unreachable. That leaves the three RMS norms, the kv projection and the output \
             projection, so one of those differs. file-eps {r_file:.3e}, 1e-6 {r_hard:.3e}."
        );
    }
}
