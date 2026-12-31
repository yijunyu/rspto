//! The MLA (multi-head latent attention) block, with its widths DERIVED.
//!
//! This started in an example with five hardcoded GLM constants -- `1536`, `16384`, `512`, `256` and `heads = 64` -- and
//! Kimi K3 panicked on it at block 3, because its MLA has 96 heads and two different latent widths. Every constant is now
//! read from the tensor that carries it, and the per-head loop turned out to be a single matmul (see `absorb_v`).
//!
//! The shapes, from the checkpoints themselves:
//!
//! ```text
//!                GLM 5.3                    Kimi K3
//!   q_a          [d, 1536]                   [d, 1536]
//!   q_b          [1536, 16384]  64x256       [1536, 18432]  96x192
//!   kv_a_mqa     [d, 512]                    [d, 576]       576 = 512 latent + 64 rope
//!   kv_a_norm    [512]                       [512]          <- what the projections consume
//!   v_b          [512, 256, 64]              [512, 128, 96] [lat, per_head, heads] in BOTH
//! ```



/// One MLA block, one token. Widths are derived; nothing about GLM is assumed.
/// IS PLAIN CAUSAL ATTENTION EXACTLY UPSTREAM'S RESULT, AT THIS LENGTH?
///
/// GLM-5.3's MLA is SPARSE: upstream replaces the causal mask with a selection
/// (`sel = build_kpool_select(...)`, handed to `build_attn_mha` with `n_sel`), and
/// its own comment calls that width *"the top pools plus the optional tail, also the
/// sparse attention bound"* (`src/models/glm5-next.cpp:309-313`):
///
/// ```text
/// n_top_pool = min(n_pool, indexer_top_k / kpool)
/// n_sel      = kpool*n_top_pool + (kpool_select_tail ? kpool - 1 : 0)
/// ```
///
/// `n_pool` is the pool count over the KV, so `n_pool ~ ceil(n_kv / kpool)`. While
/// `n_pool <= indexer_top_k / kpool` the `min` picks `n_pool`: EVERY pool is
/// selected, the selection covers the whole KV, and a plain causal softmax is not an
/// approximation of upstream -- it is the same computation. The bound is therefore
/// `n_kv <= indexer_top_k`, which this checkpoint states as
/// `glm5-next.attention.indexer.top_k = 2048` (with `pool_size = 4`).
///
/// ROUND 462 decided NOT to implement the selection. It cannot be exercised: this is
/// an f64 reference at minutes per token, and 2048 positions is orders of magnitude
/// beyond any prefill it has run or will run. An unexercised sparse path would be a
/// second implementation nobody checks -- which is exactly the mistake round 459
/// found between `glm5_stream` and the example. The boundary is enforced instead, so
/// the divergence stays LATENT and SAID rather than silent.
///
/// `None` for `indexer_top_k` means the checkpoint declares no indexer, and causal is
/// then unconditionally right.
pub fn causal_is_exact(n_tokens: usize, indexer_top_k: Option<usize>) -> bool {
    match indexer_top_k {
        None => true,
        Some(top_k) => n_tokens <= top_k,
    }
}

/// WHY THE TOKEN COMPARISON IS NOT AVAILABLE FROM THIS PAIR (round 463).
///
/// For fifteen rounds the KDA half's binding item was "compare the emitted token
/// against llama.cpp on the same checkpoint", pending an owner permission. Answered
/// statically, with no inference and no permission: **the upstream build on disk
/// cannot load this checkpoint, and fails before touching a single tensor.**
///
/// `src/models/glm5-next.cpp:43-44` reads two hyperparameters as REQUIRED
/// (`llama_model_loader::get_key` takes `bool required = true`):
///
///   | the build requires | this checkpoint carries |
///   | ------------------ | ----------------------- |
///   | `attention.indexer.kpool` | `attention.indexer.pool_size = 4` |
///   | `attention.indexer.kpool_select_tail` | nothing |
///
/// The tensor names diverge the same way -- the build resolves
/// `LLM_TENSOR_INDEXER_KPOOL_GATE/APE` to `blk.N.indexer_compressor_gate/ape`,
/// where the file carries `blk.N.indexer.pool_gate/pool_ape` -- and the SHAPES MATCH
/// EXACTLY ({4096, 128} and {128, 4}), so these are renames, not different tensors.
/// Four names agree already (`indexer.k_norm`, `.proj`, `.attn_k`, `.attn_q_b`).
///
/// A second, independent block: `glm5-next.cpp` never reads
/// `LLM_KV_ATTENTION_INDEXER_TYPES` (only `hy-v4` and `minimax-m3` do), so
/// `is_indexer_full` stays false for every trunk layer; the graph build then reaches
/// `GGML_ASSERT(sel != nullptr && "shared indexer layer must follow a full indexer layer")`
/// at the first MLA layer. Even with the key names fixed, this build would abort.
///
/// **So the permission was never the blocker.** The oracle has to come from the
/// COMPONENT level -- which rounds 454-456 already built four of, against
/// `ggml_gated_delta_net_ext`, `ggml_rms_norm`/`ggml_scale` and `ggml_ssm_conv`,
/// by linking `libggml` and calling the public ops directly. That needs no model load,
/// no checkpoint and no permission.

/// `<arch>.attention.indexer.top_k` from the checkpoint, if it carries one.
///
/// Read, never assumed: round 450 lost a round to assuming a metadata key was absent
/// when the file carried it (`linear_attention.gate_lower_bound`).
pub fn indexer_top_k(meta: &[(String, crate::gguf::MetaValue)]) -> Option<usize> {
    use crate::gguf::MetaValue as V;
    meta.iter()
        .find(|(k, _)| k.ends_with("attention.indexer.top_k"))
        .and_then(|(_, v)| match v {
            V::U32(x) => Some(*x as usize),
            V::I32(x) if *x > 0 => Some(*x as usize),
            V::U64(x) => Some(*x as usize),
            V::I64(x) if *x > 0 => Some(*x as usize),
            _ => None,
        })
}

/// THE MLA HEAD COUNT COMES FROM THE FILE, and there is no default.
///
/// `mla_n` needs `heads` to split `k_b`/`v_b` into per-head slabs, and it cannot be derived
/// from the tensors alone: `q_b` gives `heads * hd` and `k_b` gives `hd * lat * heads`, which
/// are the same product twice and never separate the two factors. So it has to be read, and
/// `attention.head_count` is the key that carries it under every arch prefix seen here
/// (`glm5-next.`, `kimi-k3.`, `deepseek2.`) -- hence the suffix match, as in `indexer_top_k`.
///
/// Returns `None` rather than a default. A default here would silently give one model another
/// model's head count and split the absorption tensors into slabs that are the wrong width,
/// which produces finite numbers and a wrong answer -- the failure this campaign keeps closing.
pub fn mla_head_count(meta: &[(String, crate::gguf::MetaValue)]) -> Option<usize> {
    use crate::gguf::MetaValue as V;
    meta.iter()
        .find(|(k, _)| k.ends_with("attention.head_count"))
        .and_then(|(_, v)| match v {
            V::U32(x) if *x > 0 => Some(*x as usize),
            V::I32(x) if *x > 0 => Some(*x as usize),
            V::U64(x) if *x > 0 => Some(*x as usize),
            V::I64(x) if *x > 0 => Some(*x as usize),
            _ => None,
        })
}



/// THE TWO ABSORPTION TENSORS ARE STORED TRANSPOSED RELATIVE TO EACH OTHER (round 466).
///
/// `attn_k_b` and `attn_v_b` both map the KV latent to a per-head vector, so it is natural
/// to index them with one formula. **That is wrong, and silently so.** Upstream declares them
/// with their first two axes in OPPOSITE order (src/models/glm5-next.cpp:135-136):
///
/// | tensor | upstream declaration | GLM-5.3-Flash-Q2 carries |
/// | ------ | -------------------- | ------------------------ |
/// | `wk_b` | `{qk_nope_head_dim, kv_lora_rank, n_head}` | `[256, 512, 64]` |
/// | `wv_b` | `{kv_lora_rank, n_embd_head_v, n_head}` | `[512, 256, 64]` |
///
/// `ne[0]` is the fastest-varying axis, so within one head `wk_b` is `[head_dim][latent]` column-
/// major -- element `(r, c)` at `c * hd + r` -- while `wv_b` is row-major, element `(r, c)` at
/// `r * lat + c`. **A single formula is right for exactly one of them.**
///
/// Nothing catches the mistake: a head's slab is `hd * lat` elements whichever way it is read,
/// so every bounds check and every length assertion passes, and a transposed read of a real
/// weight matrix is still a plausible linear map. This is the same signature as the convolution
/// tap layout (round 456) and the beta transpose (round 452).
///
/// The head dims are also DIFFERENT HYPERPARAMETERS -- `qk_nope_head_dim` for the key and
/// `n_embd_head_v` for the value. They are both 256 in this checkpoint, so deriving one from
/// the other works here and would break on a model where they differ. Each is derived from its
/// own tensor below.

/// `wk_b . latent` per head. `wkb` is `[hd, lat, heads]` with `hd` fastest.
pub fn absorb_k(wkb: &[f32], latent: &[f64], heads: usize, lat: usize) -> Vec<f64> {
    assert_eq!(wkb.len() % (lat * heads), 0, "attn_k_b is {} not hd x {lat} x {heads}", wkb.len());
    let hd = wkb.len() / (lat * heads);
    assert_eq!(latent.len(), lat, "latent is {} not {lat}", latent.len());
    let mut out = vec![0.0f64; heads * hd];
    for h in 0..heads {
        let slab = h * hd * lat;
        for r in 0..hd {
            // column-major within the head: ne[0] = hd, so (r, c) lives at c * hd + r
            out[h * hd + r] = (0..lat).map(|c| wkb[slab + c * hd + r] as f64 * latent[c]).sum();
        }
    }
    out
}

/// `wv_b . latent` per head. `wvb` is `[lat, hd, heads]` with `lat` fastest -- the TRANSPOSE
/// of [`absorb_k`]'s layout, which is the whole point of having two functions.
pub fn absorb_v(wvb: &[f32], latent: &[f64], heads: usize, lat: usize) -> Vec<f64> {
    assert_eq!(wvb.len() % (lat * heads), 0, "attn_v_b is {} not {lat} x hd x {heads}", wvb.len());
    let hd = wvb.len() / (lat * heads);
    assert_eq!(latent.len(), lat, "latent is {} not {lat}", latent.len());
    let mut out = vec![0.0f64; heads * hd];
    for h in 0..heads {
        let slab = h * hd * lat;
        for r in 0..hd {
            // row-major within the head: ne[0] = lat, so (r, c) lives at r * lat + c
            out[h * hd + r] = (0..lat).map(|c| wvb[slab + r * lat + c] as f64 * latent[c]).sum();
        }
    }
    out
}

/// THE ATTENTION HALF, so an oracle can reach it (round 467).
///
/// `q`, `ks` and `vs` are per token, each `heads * hd` wide, with `ks`/`vs` already absorbed
/// by [`absorb_k`] / [`absorb_v`]. Causal: position `t` attends to `0..=t`.
///
/// **The scale is the UNABSORBED head dim**, `1/sqrt(hd)`. Upstream uses
/// `kq_scale = 1/sqrt(n_embd_head_k_mla)`, which with `n_rot == 0` is `qk_nope_head_dim` --
/// `k_b`'s own `ne[0]`. A reader composing upstream's ABSORBED form sees a query of width
/// `kv_lora_rank` and reaches for `1/sqrt(kv_lora_rank)`; that is wrong, and the reason is
/// worth stating: upstream applies `kq_scale` to `q^T W latent`, which is the SAME SCALAR this
/// form computes. The absorbed query's larger width changes no dot product, only how it is
/// bracketed, so the scale cannot depend on it.
pub fn mla_attend(q: &[Vec<f64>], ks: &[Vec<f64>], vs: &[Vec<f64>], heads: usize, hd: usize)
    -> Vec<Vec<f64>> {
    let n = q.len();
    let mut out = Vec::with_capacity(n);
    for t in 0..n {
        let mut o = vec![0.0f64; heads * hd];
        for h in 0..heads {
            let mut sc = Vec::with_capacity(t + 1);
            for s in 0..=t {
                let acc: f64 = (0..hd).map(|r| q[t][h * hd + r] * ks[s][h * hd + r]).sum();
                sc.push(acc / (hd as f64).sqrt());
            }
            let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
            let z: f64 = ex.iter().sum();
            for s in 0..=t {
                let wt = ex[s] / z;
                for r in 0..hd { o[h * hd + r] += wt * vs[s][h * hd + r]; }
            }
        }
        out.push(o);
    }
    out
}

/// THE GLM5-NEXT N-TOKEN MLA BLOCK (lifted into the library in round 467).
///
/// This lived inside `examples/prefill_kda.rs` until round 467. Round 466 found the eleventh
/// divergence in it -- `attn_k_b` read with `attn_v_b`'s layout -- and also found that nothing
/// could put it under an oracle while it was example code: `cargo test` does not reach an example,
/// and neither can a crosscheck driver. Lifting it is the prerequisite for verifying it.
///
/// The chain, in upstream's order (`src/models/glm5-next.cpp:1027-1073`):
///
/// | step | upstream | here |
/// | ---- | -------- | ---- |
/// | input norm | `build_norm(cur, attn_norm, RMS)` | `gated_rms_norm` with a ones gate |
/// | query latent | `qr = wq_a . cur` | same |
/// | **latent norm** | `qr = build_norm(qr, attn_q_a_norm, RMS)` | round 461's fix |
/// | query | `q = wq_b . qr` | same |
/// | kv latent | `kv_cmpr = wkv_a_mqa . cur` | same |
/// | absorption | `q_absorbed = wk_b . permute(q)` | on the KEY side, see below |
/// | attention | `build_attn_mha(..., wv_b, kq_scale)` | causal softmax, see below |
/// | output | `wo . out` | same |
///
/// **Two deliberate differences from upstream, both exact.**
///
/// 1. Upstream absorbs `wk_b` into the QUERY and keeps only the latent in the cache. Here the
///    absorption is applied to the KEY instead. The two are the same product by associativity:
///    `(wk_b q)^T latent = q^T (wk_b^T latent)`. Upstream's form exists to shrink the KV cache,
///    which this path does not have.
/// 2. Upstream replaces the causal mask with a kpool SELECTION. Below the checkpoint's own
///    `attention.indexer.top_k` every pool is selected and dense causal IS upstream's
///    computation -- see [`causal_is_exact`], which the caller must check. Above the bound this
///    function would silently attend to positions upstream drops.
///
/// **The scale is the UNABSORBED head dim.** `kq_scale = 1/sqrt(n_embd_head_k_mla)`, and with
/// `n_rot == 0` ("GLM5-Next MLA is nope-only") that equals `qk_nope_head_dim`, which is `k_b`'s
/// own `ne[0]` -- 256 here. It is NOT the latent width (512), which is what a reader composing
/// the absorbed form reaches for naturally.
pub struct MlaWeights<'a> {
    pub attn_norm: &'a [f32],
    pub q_a: &'a [f32],
    pub q_a_norm: &'a [f32],
    pub q_b: &'a [f32],
    pub kv_a_mqa: &'a [f32],
    /// ROUND 475: the KV-latent RMS weight. Upstream REQUIRES it --
    /// `deepseek2.cpp:204` asserts the tensor exists and `:307`/`:531` and
    /// `glm5-next.cpp:1037` all run
    /// `kv_cmpr = build_norm(kv_cmpr, attn_kv_a_norm, RMS)` before the
    /// absorption tensors see the latent. Both drivers used to read this tensor
    /// for its LENGTH alone (`dequant_any(..)?.len()`, as the latent width) and
    /// discard its values, so the latent reached `k_b`/`v_b` unnormalised.
    /// Unlike `q_a_norm`, this one is NOT unreachable at one token: at n = 1 the
    /// output IS the v path, so a missing KV norm corrupts even that case.
    pub kv_a_norm: &'a [f32],
    pub k_b: &'a [f32],
    pub v_b: &'a [f32],
    pub output: &'a [f32],
}

/// One MLA block over `xs` (one row per token). `lat` is the width the k/v projections consume
/// (`attn_kv_a_norm`'s length -- `kv_a_mqa` can emit MORE, as on Kimi where 576 = 512 + 64).
pub fn mla_n(w: &MlaWeights, xs: &[Vec<f64>], heads: usize, lat: usize, d: usize, eps: f64)
    -> Vec<Vec<f64>> {
    let n = xs.len();
    let mv = |m: &[f32], xv: &[f64], k: usize, rows: usize| -> Vec<f64> {
        (0..rows).map(|r| (0..k).map(|c| m[r * k + c] as f64 * xv[c]).sum()).collect()
    };
    let nw: Vec<f64> = w.attn_norm.iter().map(|v| *v as f64).collect();
    let qan: Vec<f64> = w.q_a_norm.iter().map(|v| *v as f64).collect();
    // EVERY WIDTH IS DERIVED from a tensor, never a GLM constant: the decode driver had its
    // hardcoded widths removed in rounds 291-292 and the prefill never did, which is why the
    // prefill could not serve Kimi. `hd` is `k_b`'s own ne[0].
    assert_eq!(w.k_b.len() % (lat * heads), 0, "k_b is {} not hd x {lat} x {heads}", w.k_b.len());
    let hd = w.k_b.len() / (lat * heads);
    let q_lora = w.q_a.len() / d;
    assert_eq!(qan.len(), q_lora, "attn_q_a_norm is {} not the q latent width {q_lora}", qan.len());
    let ones_d = vec![1.0f64; d];
    let ones_q = vec![1.0f64; q_lora];

    let (mut qs, mut ks, mut vs) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
    for x in xs.iter() {
        let xin = crate::kda_block::gated_rms_norm(x, &nw, &ones_d, eps);
        let qa_raw = mv(w.q_a, &xin, d, q_lora);
        // ROUND 461: the query latent is RMS-normed with the checkpoint's own weight before
        // `q_b`. The gate is ones: a plain RMS norm, not the gated one the KDA output needs.
        let qa = crate::kda_block::gated_rms_norm(&qa_raw, &qan, &ones_q, eps);
        qs.push(mv(w.q_b, &qa, q_lora, heads * hd));
        // ROUND 475: normalise the KV latent before the absorption tensors, as
        // upstream does. `kv_a_mqa` may emit MORE than `lat` (Kimi: 576 = 512
        // latent + 64 rope), and the norm applies to the latent PREFIX only --
        // which is why `lat` is `attn_kv_a_norm`'s own width.
        let kva_raw = mv(w.kv_a_mqa, &xin, d, lat);
        let kvan: Vec<f64> = w.kv_a_norm.iter().map(|v| *v as f64).collect();
        assert_eq!(kvan.len(), lat, "attn_kv_a_norm is {} not the latent width {lat}", kvan.len());
        let ones_lat = vec![1.0f64; lat];
        let kva = crate::kda_block::gated_rms_norm(&kva_raw, &kvan, &ones_lat, eps);
        // ROUND 466: k_b and v_b are stored TRANSPOSED relative to each other -- see `absorb_k`.
        ks.push(absorb_k(w.k_b, &kva, heads, lat));
        vs.push(absorb_v(w.v_b, &kva, heads, lat));
    }

    // the attention itself lives in `mla_attend`, which an oracle can reach
    mla_attend(&qs, &ks, &vs, heads, hd)
        .into_iter()
        .map(|o| mv(w.output, &o, heads * hd, d))
        .collect()
}

/// THE OUTPUT PROJECTION, with its width taken from the tensor.
///
/// This existed in both drivers as a hand-written loop, and the decode driver's had **8192** hardcoded -- GLM's
/// `heads*head_dim`. On Kimi the block produces 12288 values, so it summed only the first 8192 AND strode `wo` by 8192
/// instead of 12288, reading the wrong rows. GLM agreed with the prefill because 8192 IS its width; Kimi produced 10374
/// from decode and 36382 from prefill until this was found by comparing the two.
///
/// `wo` is `[width, d]` row-major, so `width = wo.len() / d` -- asserted against the block's own output length, because a
/// silent mismatch here is a plausible-looking number, not an error.
pub fn output_projection(wo: &[f32], o: &[f64], d: usize) -> Vec<f64> {
    assert!(d > 0, "d must be positive");
    assert_eq!(wo.len() % d, 0, "attn_output is {} not a multiple of {d}", wo.len());
    let width = wo.len() / d;
    assert_eq!(width, o.len(), "attn_output is {width} wide but the block produced {}", o.len());
    (0..d)
        .map(|r| (0..width).map(|c| wo[r * width + c] as f64 * o[c]).sum())
        .collect()
}

#[cfg(test)]
mod regression {
    /// THE 8192 BUG: a width taken from the driver instead of the tensor.
    ///
    /// Kimi's block produces 12288 values. Summing the first 8192 of them AND striding `wo` by 8192 gives a number that is
    /// finite, plausible and wrong -- which is why it survived nine rounds of looking. This test computes both.
    #[test]
    fn the_output_projection_uses_the_tensors_width_not_8192() {
        let d = 4usize;
        let kimi_width = 12usize; // stands in for 12288
        let wo: Vec<f32> = (0..kimi_width * d).map(|i| (i as f32 * 0.017).sin()).collect();
        let o: Vec<f64> = (0..kimi_width).map(|i| (i as f64 * 0.11).cos()).collect();
        let right = output_projection(&wo, &o, d);
        assert_eq!(right.len(), d);
        assert!(right.iter().all(|v| v.is_finite()));

        // the BUG, reproduced exactly: width hardcoded to 8 instead of 12
        let buggy: Vec<f64> = (0..d)
            .map(|r| (0..8.min(o.len())).map(|c| wo.get(r * 8 + c).copied().unwrap_or(0.0) as f64 * o[c]).sum())
            .collect();
        assert!(
            right.iter().zip(&buggy).any(|(a, b)| (a - b).abs() > 1e-9),
            "the hardcoded-8 projection produced the same answer as the correct one, so this test cannot detect the bug"
        );

        // and a width the driver cannot guess from the block's output is REFUSED, not silently used
        let short = vec![0.0f64; kimi_width - 1];
        assert!(std::panic::catch_unwind(|| output_projection(&wo, &short, d)).is_err());
    }

    use super::*;

    /// The per-head loop this replaced, kept verbatim as the reference it was.
    fn per_head_loop(wvb: &[f32], kva: &[f64], lat: usize, per_head: usize, heads: usize) -> Vec<f64> {
        let mut vcat = vec![0.0f64; heads * per_head];
        for h in 0..heads {
            for r in 0..per_head {
                let mut acc = 0.0;
                for c in 0..lat {
                    acc += wvb[(h * per_head + r) * lat + c] as f64 * kva[c];
                }
                vcat[h * per_head + r] = acc;
            }
        }
        vcat
    }

    /// ROUND 477: THE EQUALITY THAT MADE THE ONE-TOKEN PATH RETIREABLE.
    ///
    /// `absorb_v` reads its head slabs as `wvb[h*hd*lat + r*lat + c]`, and a flat matmul over the whole
    /// matrix reads `wvb[(h*hd + r)*lat + c]`. Those indices are EQUAL, so the per-head form and the
    /// flat form are the same map -- which is why round 477 could delete `mla_1token` in favour of
    /// `mla_n` at n = 1 without changing a number. If a layout argument is ever wrong, this fails.
    #[test]
    fn the_per_head_slabs_equal_a_flat_matmul_over_the_whole_matrix() {
        // GLM's shape, then Kimi's: different heads, different per-head width, same layout.
        for (lat, per_head, heads) in [(8usize, 4usize, 3usize), (8, 2, 6)] {
            let n = lat * per_head * heads;
            let wvb: Vec<f32> = (0..n).map(|i| ((i % 97) as f32 - 48.0) * 0.013).collect();
            let kva: Vec<f64> = (0..lat).map(|i| (i as f64 * 0.31).cos()).collect();
            let a = absorb_v(&wvb, &kva, heads, lat);
            let b = per_head_loop(&wvb, &kva, lat, per_head, heads);
            assert_eq!(a.len(), b.len());
            for i in 0..a.len() {
                assert!((a[i] - b[i]).abs() < 1e-12, "index {i}: {} vs {}", a[i], b[i]);
            }
        }
    }
}

#[cfg(test)]
mod tests {

    /// ROUND 466: the two absorption tensors are stored TRANSPOSED relative to each other, so
    /// one indexing formula cannot serve both. With a one-hot latent, each function must pick
    /// out its own layout's column -- and the two must DISAGREE on the same buffer, which is the
    /// property a single shared formula silently violated.
    #[test]
    fn the_absorption_tensors_are_read_with_opposite_layouts() {
        let (heads, hd, lat) = (2usize, 3usize, 4usize);
        // one head slab, distinct values: w[i] = i, so a mis-indexed read is visible.
        let w: Vec<f32> = (0..(heads * hd * lat)).map(|i| i as f32).collect();
        // a one-hot latent at c = 2 selects one column of each layout.
        let mut latent = vec![0.0f64; lat];
        latent[2] = 1.0;
        let k = absorb_k(&w, &latent, heads, lat);
        let v = absorb_v(&w, &latent, heads, lat);
        // k: (r, 2) at 2 * hd + r  ->  head 0 gives [6, 7, 8]
        assert_eq!(&k[0..hd], &[6.0, 7.0, 8.0]);
        // v: (r, 2) at r * lat + 2  ->  head 0 gives [2, 6, 10]
        assert_eq!(&v[0..hd], &[2.0, 6.0, 10.0]);
        // head 1 is offset by one full slab of hd * lat = 12
        assert_eq!(&k[hd..], &[18.0, 19.0, 20.0]);
        assert_eq!(&v[hd..], &[14.0, 18.0, 22.0]);
        assert_ne!(k, v, "a single shared indexing formula would make these equal, which is \
                          exactly the bug: the slab size hd * lat is the same either way, so \
                          nothing else detects the transpose");
    }

    /// ROUND 466: hd and lat differ in the real checkpoint (256 vs 512), which is what makes the
    /// transposed read in-bounds-but-wrong rather than a crash. A square slab would hide it.
    #[test]
    fn a_nonsquare_slab_is_what_makes_the_transpose_silent() {
        let (heads, hd, lat) = (1usize, 2usize, 5usize);
        let w: Vec<f32> = (0..(hd * lat)).map(|i| i as f32).collect();
        let latent: Vec<f64> = (0..lat).map(|c| (c + 1) as f64).collect();
        let k = absorb_k(&w, &latent, heads, lat);
        let v = absorb_v(&w, &latent, heads, lat);
        assert_ne!(k, v, "hd = {hd} != lat = {lat}, so the two layouts must differ");
        // both stay inside the slab: the transpose is silent, not out of range
        assert_eq!(k.len(), hd);
        assert_eq!(v.len(), hd);
    }
    use super::*;

    /// ROUND 462: the sparse-attention bound, from upstream's own derivation.
    #[test]
    fn causal_is_exact_only_up_to_the_indexer_top_k() {
        // GLM-5.3-Flash-Q2 states indexer.top_k = 2048.
        assert!(causal_is_exact(5, Some(2048)), "every prefill this campaign has run is far below");
        assert!(causal_is_exact(2048, Some(2048)), "the bound is inclusive: all pools are still selected");
        assert!(!causal_is_exact(2049, Some(2048)), "one past the bound the selection starts dropping pools");
        // No indexer declared: causal is unconditionally right, at any length.
        assert!(causal_is_exact(1 << 20, None));
    }

    /// The key must be READ, not assumed -- round 450's lesson.
    #[test]
    fn the_indexer_top_k_is_read_from_the_metadata() {
        use crate::gguf::MetaValue as V;
        let meta = vec![
            ("glm5-next.attention.indexer.head_count".to_string(), V::U32(32)),
            ("glm5-next.attention.indexer.top_k".to_string(), V::U32(2048)),
            ("glm5-next.attention.indexer.pool_size".to_string(), V::U32(4)),
        ];
        assert_eq!(indexer_top_k(&meta), Some(2048));
        // No indexer must report None, never a default: a default here would
        // silently bound a model whose real bound is something else.
        assert_eq!(indexer_top_k(&[]), None);
        // head_count must not be mistaken for top_k by a looser suffix match.
        let only_heads = vec![("glm5-next.attention.indexer.head_count".to_string(), V::U32(32))];
        assert_eq!(indexer_top_k(&only_heads), None);
    }

    /// Build a small but complete MLA weight set. Every width is derived from the
    /// others exactly as `mla_n` derives them, so a dimension slip fails loudly
    /// in the assertions rather than reading past the end of a buffer.
    #[cfg(test)]
    struct Toy {
        attn_norm: Vec<f32>, q_a: Vec<f32>, q_a_norm: Vec<f32>, q_b: Vec<f32>,
        kv_a_mqa: Vec<f32>, kv_a_norm: Vec<f32>, k_b: Vec<f32>, v_b: Vec<f32>, output: Vec<f32>,
    }

    fn toy(d: usize, q_lora: usize, lat: usize, heads: usize, hd: usize) -> Toy {
        let f = |n: usize, s: f32, o: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 * s).sin() * 0.4 + o)).collect()
        };
        Toy {
            attn_norm: f(d, 0.21, 1.0),
            q_a: f(d * q_lora, 0.11, 0.0),
            q_a_norm: f(q_lora, 0.31, 1.0),
            q_b: f(q_lora * heads * hd, 0.07, 0.0),
            kv_a_mqa: f(lat * d, 0.05, 0.0),
            kv_a_norm: f(lat, 0.17, 1.0),
            k_b: f(hd * lat * heads, 0.13, 0.0),
            v_b: f(lat * hd * heads, 0.03, 0.0),
            output: f(heads * hd * d, 0.02, 0.0),
        }
    }

    impl Toy {
        fn weights(&self) -> MlaWeights<'_> {
            MlaWeights {
                attn_norm: &self.attn_norm, q_a: &self.q_a, q_a_norm: &self.q_a_norm,
                q_b: &self.q_b, kv_a_mqa: &self.kv_a_mqa, kv_a_norm: &self.kv_a_norm,
                k_b: &self.k_b, v_b: &self.v_b, output: &self.output,
            }
        }
    }

    /// ROUND 475: MEASURE the one-token reduction instead of asserting it.
    ///
    /// `mla_1token`'s doc table claims `attn_q_a_norm` cannot affect the result at
    /// n = 1, because softmax over a single key is exactly 1.0 whatever the query
    /// is. `mla_n` genuinely CONSUMES `q_a_norm`, so running it twice at n = 1 with
    /// different norm weights can really fail -- which is what makes this a test and
    /// not a restatement of the claim. The outputs must be BIT-identical, not merely
    /// close: the query never enters the arithmetic that produces them.
    #[test]
    fn at_one_token_the_query_latent_norm_cannot_change_the_result() {
        let (d, q_lora, lat, heads, hd) = (4usize, 3usize, 5usize, 2usize, 3usize);
        let mut a = toy(d, q_lora, lat, heads, hd);
        let xs = vec![(0..d).map(|i| 0.5 + i as f64 * 0.1).collect::<Vec<f64>>()];
        let y1 = mla_n(&a.weights(), &xs, heads, lat, d, 1e-6);

        // a wholly different query-latent norm -- same every other weight
        a.q_a_norm = (0..q_lora).map(|i| 3.0 - i as f32 * 0.7).collect();
        let y2 = mla_n(&a.weights(), &xs, heads, lat, d, 1e-6);
        assert_eq!(y1, y2, "at one token the query cannot reach the output, so q_a_norm must not move it");

        // guard the test itself: at TWO tokens the same perturbation MUST move the
        // result, otherwise this test would pass on a q_a_norm that is wired nowhere.
        let xs2 = vec![xs[0].clone(), (0..d).map(|i| 0.2 - i as f64 * 0.05).collect()];
        let b = toy(d, q_lora, lat, heads, hd);
        let z1 = mla_n(&b.weights(), &xs2, heads, lat, d, 1e-6);
        let z2 = mla_n(&a.weights(), &xs2, heads, lat, d, 1e-6);
        assert!(z1[1].iter().zip(&z2[1]).any(|(p, q)| (p - q).abs() > 1e-12),
                "q_a_norm is wired nowhere: it fails to move even the n = 2 result");
    }

    /// ROUND 475: the KV-latent norm IS live, at every n including one.
    ///
    /// Upstream runs `build_norm(kv_cmpr, attn_kv_a_norm, RMS)` before the absorption
    /// tensors (`glm5-next.cpp:1037`, `deepseek2.cpp:307` and `:531`, asserted
    /// non-null at `:204`). Both drivers used to read that tensor for its LENGTH alone
    /// and discard its values, so the latent arrived unnormalised. Unlike `q_a_norm`
    /// this one is NOT unreachable at one token -- there the output IS the v path --
    /// so perturbing it must move BOTH the n = 1 and the n = 2 result.
    #[test]
    fn the_kv_latent_norm_changes_the_result_at_one_token_and_beyond() {
        let (d, q_lora, lat, heads, hd) = (4usize, 3usize, 5usize, 2usize, 3usize);
        let a = toy(d, q_lora, lat, heads, hd);
        let mut c = toy(d, q_lora, lat, heads, hd);
        c.kv_a_norm = (0..lat).map(|i| 2.5 - i as f32 * 0.4).collect();

        for n in [1usize, 2usize] {
            let xs: Vec<Vec<f64>> = (0..n)
                .map(|t| (0..d).map(|i| 0.5 + i as f64 * 0.1 - t as f64 * 0.2).collect())
                .collect();
            let y = mla_n(&a.weights(), &xs, heads, lat, d, 1e-6);
            let z = mla_n(&c.weights(), &xs, heads, lat, d, 1e-6);
            assert!(y[n - 1].iter().zip(&z[n - 1]).any(|(p, q)| (p - q).abs() > 1e-9),
                    "the KV latent norm does not reach the n = {n} output, so it is not applied");
        }
    }

    /// THE LATENT IS THE NORM'S WIDTH, NOT THE EMITTER'S. Kimi's `kv_a_mqa` emits 576 values --
    /// 512 latent plus 64 rope -- while `attn_kv_a_norm` is 512 wide, and taking 576 as the latent
    /// once gave 6291456/576 = 10922.67, a number that appears nowhere in the checkpoint.
    ///
    /// Round 477 moved this check UP to `mla_n`, where the rule now lives: `mla_n` projects only
    /// `lat` rows out of `kv_a_mqa`, so the rope tail must be UNREAD. Scribbling over that tail must
    /// therefore leave the output bit-identical -- a stronger statement than the retired test's,
    /// which only checked that a wrong width was refused.
    #[test]
    fn mla_n_reads_only_the_latent_prefix_of_kv_a_mqa() {
        let (d, q_lora, lat, heads, hd, rope) = (4usize, 3usize, 5usize, 2usize, 3usize, 2usize);
        let mut a = toy(d, q_lora, lat, heads, hd);
        let wide: Vec<f32> = (0..(lat + rope) * d).map(|i| ((i as f32) * 0.07).sin() * 0.3).collect();
        a.kv_a_mqa = wide.clone();
        let xs = vec![(0..d).map(|i| 0.5 + i as f64 * 0.1).collect::<Vec<f64>>(),
                      (0..d).map(|i| 0.2 - i as f64 * 0.03).collect()];
        let y1 = mla_n(&a.weights(), &xs, heads, lat, d, 1e-6);

        let mut scribbled = wide;
        for v in scribbled[lat * d..].iter_mut() { *v = 7.5; }
        a.kv_a_mqa = scribbled;
        let y2 = mla_n(&a.weights(), &xs, heads, lat, d, 1e-6);
        assert_eq!(y1, y2, "mla_n read past the latent width into kv_a_mqa's rope tail");
    }

    /// A whole block on synthetic tensors, through the path the drivers now use: `mla_n` at n = 1.
    /// This replaces the `mla_1token` test round 477 retired -- same property, one path.
    #[test]
    fn a_block_runs_at_one_token_and_its_widths_come_from_the_tensors() {
        let (d, q_lora, lat, heads, hd) = (4usize, 3usize, 5usize, 2usize, 3usize);
        let a = toy(d, q_lora, lat, heads, hd);
        let xs = vec![(0..d).map(|i| 0.5 + i as f64 * 0.1).collect::<Vec<f64>>()];
        let y = mla_n(&a.weights(), &xs, heads, lat, d, 1e-6);
        assert_eq!(y.len(), 1);
        assert_eq!(y[0].len(), d);
        assert!(y[0].iter().all(|v| v.is_finite()));

        let xs2 = vec![(0..d).map(|i| 0.7 - i as f64 * 0.05).collect::<Vec<f64>>()];
        let y2 = mla_n(&a.weights(), &xs2, heads, lat, d, 1e-6);
        assert!(y[0].iter().zip(&y2[0]).any(|(p, q)| (p - q).abs() > 1e-9), "the block ignores its input");
    }

    /// The head count is READ, never defaulted: a default would split the absorption tensors into
    /// slabs of the wrong width and still produce finite numbers.
    #[test]
    fn the_mla_head_count_comes_from_the_file_or_not_at_all() {
        use crate::gguf::MetaValue as V;
        assert_eq!(mla_head_count(&[("glm5-next.attention.head_count".to_string(), V::U32(64))]), Some(64));
        assert_eq!(mla_head_count(&[]), None, "an absent head count must be None, never a default");
        assert_eq!(mla_head_count(&[("x.attention.head_count".to_string(), V::U32(0))]), None, "zero is not a head count");
    }
}
