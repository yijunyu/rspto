//! The KDA (gated delta-rule) block's arithmetic, as a CPU reference.
//!
//! GLM 5.3's trunk is 34 KDA blocks of 46, and Kimi K3's is 69 of 93. Every PIECE is device-certified --
//! `kda_q/k/v` at 2.514e-07, both low-rank gate pairs (two of them BIT-EXACT), the delta kernel, and the
//! 8192-wide conv -- but nothing yet composes them, and a composition cannot be checked against a device
//! until it exists. This is that composition, in f64, with the properties the recurrence must have stated as
//! tests rather than assumed.
//!
//! The per-step form (one token, one head):
//!
//!   decay_t = exp(-exp(a_log[h]) * softplus(f_t + dt_bias))        per channel
//!   S_t     = S_{t-1} * decay_t + beta_t * (v_t - S_{t-1} k_t) (x) k_t
//!   o_t     = S_t q_t                                             then gated by g_t
//!
//! `S` is [head_dim, head_dim] per head; `q`, `k`, `v` are head_dim vectors.
//!
//! # NOT YET A REFERENCE FOR GLM-5.3 (rounds 448-449)
//!
//! This module was treated for thirteen rounds as the trustworthy half of the KDA work, on the
//! grounds that every PIECE is device-certified. That certification covered the PROJECTIONS, not
//! the recurrence, and a differential against llama.cpp's `glm5-next` implementation found six
//! output-changing divergences. Four are fixed here; THREE REMAIN and a port must not be written
//! as if they were absent:
//!
//! 1. FIXED IN 452. [`block`] takes `beta` as a `tokens * heads` slice and the callers project
//!    it per token, as they already do for q/k/v/gate. The field is GONE from [`BlockParams`],
//!    so no caller can supply a constant by accident. Round 452 also found that both drivers
//!    read `kda_beta` TRANSPOSED (`raw[c * heads + h]` for a `[4096, 64]` tensor), silently,
//!    because the product is in bounds under either reading.
//! 2. FIXED IN 450. The gate-lower-bound form is implemented and selected by
//!    [`BlockParams::gate_lower_bound`], which the examples now READ from the checkpoint
//!    (`glm5-next.linear_attention.gate_lower_bound = -5.0` in GLM-5.3-Flash-Q2) instead of
//!    assuming. `kda_safe_gate` is absent from this checkpoint's metadata entirely.
//! 3. FIXED IN 453. [`KdaState`] carries the conv history per channel AND the per-head memory
//!    matrices, and `a_sequence_in_one_call_equals_one_token_at_a_time` proves both -- with a
//!    negative control asserting that discarding the state DOES change the output, so the
//!    equivalence is not vacuous.
//!
//! ROUND 454 found a SEVENTH by numbers rather than reading -- the `1/sqrt(d)` output scale on
//! the attention read (`ops.cpp:11372, 11480`) -- and the recurrence now agrees with
//! `ggml_gated_delta_net_ext` elementwise at 2.078e-8.
//!
//! ROUND 455 verified the OUTPUT PATH by reading `build_kda_layer`'s tail, and it matches on
//! every point: the norm is per head over `head_dim` (`reshape_3d(output, head_dim,
//! n_head_kda, n_tokens)` then `LLM_NORM_RMS`), its epsilon is the model's
//! `rms_norm_eps = 1e-5`, the order is norm-then-gate, and the gate is `sigmoid(g2)` with
//! `g2 = ssm_g_b(ssm_g_a(x))`. So the epsilon-dominated regime round 454 measured is
//! UPSTREAM'S OWN behaviour, not something this reference introduced.
//!
//! ROUND 459 FOUND AN EIGHTH, in the CALLERS rather than here: the output norm's weight was
//! never loaded. Both drivers passed `vec![1.0; head_dim]` while `blk.N.kda_o_norm.weight`
//! -- 128 values, exactly `head_dim` -- sat unread in the checkpoint, and upstream applies it
//! (`normed = build_norm(o, layer.ssm_o_norm, nullptr, LLM_NORM_RMS, il)`). Nothing caught it
//! because ones ARE a valid weight vector of the right length: every shape check passed and
//! the output stayed finite. Found while lifting this composition toward the library, after
//! six line-by-line reads had gone past it -- the same blind spot as the `1/sqrt(d)` scale
//! (454) and the conv tap order (456), and the third divergence in a row that reading missed
//! and an explicit control would have caught. FIXED, with
//! `the_output_norm_weight_is_not_ignored` asserting that EVERY output channel moves when the
//! weight changes and that two channels with different weights do not scale alike.
//!
//! ALL EIGHT DIVERGENCES FOUND IN ROUNDS 448-459 ARE NOW CLOSED. What that does NOT establish is
//! that this block computes GLM-5.3: no emitted token has ever been compared against an
//! oracle. A reference that agrees with an independent implementation line by line, and whose
//! residual profile is healthy, is still a reference nobody has checked END TO END.
//!
//! Fixed in 448: the decay was applied to the value axis instead of the key axis.
//! Fixed in 450: the decay used the softplus form where this checkpoint specifies the
//! gate-lower-bound form -- an order of magnitude apart (0.08 vs 0.88 per step at the
//! checkpoint's own a_log mean), from one metadata key.
//! Fixed in 452: `beta` was a constant per head, and both drivers read `kda_beta` TRANSPOSED.
//! Fixed in 453: the conv zero-padded and the head states were rebuilt on every call.
//!
//! Measured after each: the residual rms at block 30 went 0.39 (collapsing) -> 0.7952 (451,
//! rising) -> 0.8610 (452), and the emitted token 35038 -> 39706. Round 453 changed neither,
//! as predicted: a zero-initialised carried state IS the zero-padding it replaced.
//! Fixed in 449: no SiLU after the convolution; no L2 norm on q and k; the output gate applied
//! twice (and before the norm, so it also corrupted the norm's statistics).


/// `softplus(z) = ln(1 + e^z)`, computed so that large `z` does not overflow.
/// The logistic sigmoid, `1 / (1 + e^-z)`, written to avoid overflow for large negative `z`.
/// ROUND 508: accumulate `kda_n`'s matvecs in f32 instead of widening every f32 weight to f64.
/// Off by default, because f32 accumulation over k = 4096 is a different number and the f64 arm
/// is the reference the f32 arm is diffed against. Read once, like every other DS4 gate.
/// ROUND 513: eight independent partial sums, as the SOLE f32 implementation.
///
/// Round 513 established by direct measurement that the multi-arm `mv` was the regression, not
/// any one arm: the round-510 source reproduces 135.26 ms/block while a structurally IDENTICAL
/// inline loop sitting in a `match` beside four other implementations reads 279.27 -- and the
/// f64 path, never touched, reproduces at 140.63. A `mv` holding five implementations is too
/// large to inline at its call sites, so `k` and `rows` stop being compile-time constants there
/// and the loop loses its known trip count. The sweep could measure RELATIVE differences
/// (round 512: 1.796x from acc=0 to acc=8, paired, t = -34.0) but could never deliver an
/// absolute speedup, because every arm paid the same 2x.
///
/// So the variant is chosen at COMPILE time and `mv` is back to one implementation. N = 8 is
/// round 512's best arm. `chunks_exact(8)` yields slices of exactly 8, so the inner accesses
/// are provably in bounds without an assertion that compiles away in release.
fn dot8(row: &[f32], x: &[f32]) -> f32 {
    // Slice rather than `min()`. A `min()` would SILENTLY DROP terms when `x` is shorter than
    // the row and return a quietly wrong dot product; the loop this replaces would panic there,
    // and preserving that is the point -- a matvec that computes fewer products than the row has
    // columns is a bug, not a shorter answer. It is also what tells LLVM the two chunk sequences
    // have equal length.
    let x = &x[..row.len()];
    // `as_chunks::<8>` yields `&[f32; 8]`, so every index below is a compile-time constant and
    // the tail is whatever the row length leaves over. `chunks_exact(8)` would do the same work
    // but hands back slices, which is both less information for the optimiser and a clippy
    // warning for a constant chunk size.
    let (row_chunks, row_tail) = row.as_chunks::<8>();
    let (x_chunks, x_tail) = x.as_chunks::<8>();
    let mut acc = [0.0f32; 8];
    for (rc, xc) in row_chunks.iter().zip(x_chunks) {
        for ((a, r), v) in acc.iter_mut().zip(rc).zip(xc) {
            *a += r * v;
        }
    }
    // Summed in index order, so the result is reproducible run to run.
    let mut sum = 0.0f32;
    for a in acc {
        sum += a;
    }
    for (a, b) in row_tail.iter().zip(x_tail) {
        sum += a * b;
    }
    sum
}

pub fn kda_f32_mv_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("DS4_KDA_F32_MV").is_some())
}

pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// `silu(z) = z / (1 + e^-z)`, ggml's `ggml_silu_f32` exactly (ggml-cpu/vec.h:1090).
///
/// ROUND 449: the KDA convolution is followed by a SiLU on q, k AND v in llama.cpp's
/// `build_kda_conv1d` (`Xcur = ggml_silu(ctx0, Xcur)` right after `ggml_ssm_conv`). This file
/// had no activation after the convolution at all.
pub fn silu(z: f64) -> f64 {
    z / (1.0 + (-z).exp())
}

/// L2 normalisation over one head's channels: `x / sqrt(sum(x^2) + eps)`.
///
/// ROUND 449, and it is not a free choice. llama.cpp applies `build_gdn_l2_norm(x, 1e-6)` to
/// BOTH q and k before the recurrence, commented "Match FLA l2 norm". That helper is
/// `scale(rms_norm(x, eps/n), 1/sqrt(n))` with `n = head_dim`, and since
/// `rms_norm(x, e) = x / sqrt(mean(x^2) + e)`, it expands to
/// `x / sqrt(n * (sum(x^2)/n + eps/n)) = x / sqrt(sum(x^2) + eps)` -- a plain L2 norm with the
/// epsilon inside the sum. This file normalised neither q nor k, which leaves the delta rule's
/// `S k` prediction on an unnormalised scale: the likeliest remaining cause of the residual
/// collapse the `a_log` note below measured.
/// ROUND 455: the collapse above is no longer only my algebra. A harness builds the real
/// composition with `ggml_rms_norm` and `ggml_scale` and this function agrees with it to
/// 3.3e-8 at n = 8 and n = 128 (GLM's head_dim) -- f32 precision. See `kda_crosscheck`'s
/// `L2_CASES` path.
pub fn l2_norm(x: &[f64], eps: f64) -> Vec<f64> {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() + eps).sqrt();
    x.iter().map(|v| v * inv).collect()
}

pub fn softplus(z: f64) -> f64 {
    if z > 20.0 {
        z
    } else {
        (1.0 + z.exp()).ln()
    }
}

/// One head's state: the [d, d] memory matrix.
pub type HeadState = Vec<Vec<f64>>;

pub fn new_state(d: usize) -> HeadState {
    vec![vec![0.0; d]; d]
}

/// One step of the recurrence for ONE head.
///
/// `a_log` is the head's log-decay scalar, `dt` the per-channel time step (already `f_t + dt_bias`), `beta`
/// the head's write strength, `gamma` the output gate (per channel).
#[allow(clippy::too_many_arguments)]
pub fn step(
    state: &mut HeadState,
    q: &[f64],
    k: &[f64],
    v: &[f64],
    a_log: f64,
    dt: &[f64],
    beta: f64,
    // `Some(bound)` selects the gate-lower-bound form, which is what GLM-5.3-Flash's own
    // `linear_attention.gate_lower_bound = -5.0` asks for; `None` selects the softplus form,
    // for a checkpoint that leaves the key unset. There is NO SAFE DEFAULT -- the two forms are
    // not approximations of each other.
    gate_lower_bound: Option<f64>,
) -> Vec<f64> {
    let d = q.len();
    assert_eq!(k.len(), d);
    assert_eq!(v.len(), d);
    assert_eq!(dt.len(), d);

    // ROUND 678: the decay gate as the reference prints it (`kda_g1`: the bounded
    // log-decay, per channel, before `exp`), plus the first three values of the raw output
    // and of the state row, which are the only per-element quantities the reference dump
    // shows unelided.
    if std::env::var_os("DS4_KDA_TAPS").is_some() {
        let layer = KDA_TAP_LAYER.load(std::sync::atomic::Ordering::Relaxed);
        let g1v: Vec<f64> = match gate_lower_bound {
            Some(bound) => dt.iter().map(|&z| bound * sigmoid(a_log.exp() * z)).collect(),
            None => dt.iter().map(|&z| -(a_log.exp()) * softplus(z)).collect(),
        };
        eprintln!("[kdatap] {layer} g1 {:.6}", g1v.iter().sum::<f64>());
        eprintln!("[kdatap] {layer} g13 {:?}", &g1v[..3.min(g1v.len())]);
        eprintln!("[kdatap] {layer} dt3 {:?}", &dt[..3.min(dt.len())]);
        eprintln!("[kdatap] {layer} alog {a_log:.6}");
    }

    // decay per channel
    // THE DECAY'S CONVENTION, settled by the checkpoint's own numbers rather than by taste. `kda_a_log` is ALL
    // POSITIVE (0.35..2.10, mean 1.53), so `exp(a_log)` is ~4.6 and `exp(-4.6 * softplus(dt))` with dt ~ -0.8 gives
    // a decay of 0.08: the state is wiped every step and the residual collapses to rms 0.4. Treating `a_log` as the
    // RATE ITSELF gives exp(-1.53 * 0.55) = 0.43 -- a block that forgets slowly, which is what a delta net is for.
    // ROUND 449 SETTLED THIS AGAINST AN INDEPENDENT IMPLEMENTATION, and the published form was
    // right. llama.cpp's `build_kda_layer` comments "Decay gate, ssm_a holds -exp(A_log)" and
    // builds `g1 = softplus(f_b(f_a(x)) + dt_b)` then `g1 *= A` with `A = -exp(a_log)`, and the
    // op applies `exp(g1)`. So the decay IS `exp(-exp(a_log) * softplus(f + dt_bias))`, exactly
    // the line below. The collapse these two measurements chased was not the convention:
    //   exp(-exp(a_log) * softplus(dt))  -> rms 0.39 at block 30   (a_log mean 1.53 -> decay ~0.08)
    //   exp(-a_log * softplus(dt))       -> rms 0.16 at block 7    (decay ~0.43)
    // Round 448 found one real cause (the decay was on the wrong axis) and round 449 found two
    // more (no SiLU after the conv, no L2 norm on q and k). Neither round re-measured the rms.
    // ROUND 451 RE-MEASURED IT, AND THE COLLAPSE IS GONE.
    //
    //   before rounds 448-450:  rms 0.39 at block 30, FALLING with depth
    //   after:                  rms 0.7952 at block 30, and MONOTONICALLY RISING
    //                           0.307 (blk 4) -> 0.400 (15) -> 0.552 (23) -> 0.795 (30) -> 1.594 (44)
    //
    // A residual stream is SUPPOSED to grow with depth -- each block adds to it. The falling
    // profile was the pathology; this profile is the shape the stream should have. The run
    // completes and the head emits a finite-logit token from the model's own weights.
    //
    // Five fixes were in flight when this was measured (448: the decay axis; 449: the missing
    // SiLU, the missing L2 norm, the double output gate; 450: the gate-lower-bound decay form),
    // so THIS MEASUREMENT DOES NOT ATTRIBUTE the recovery to any ONE of them. It says the
    // collapse that blocked the port for a dozen rounds is no longer there.
    //
    // WHAT IT STILL DOES NOT SAY: that this block computes GLM-5.3. Two divergences from
    // llama.cpp remain unfixed (beta is a constant per head where upstream projects it per
    // token; the conv zero-pads where upstream carries state), and nothing here compares the
    // emitted token against an oracle. A healthy rms profile is a necessary condition, not a
    // correctness proof.
    // Kept at the published KDA form, with the
    // alternative and its measurement recorded beside it, because a convention that is merely the standard one
    // should not be silently preferred to one that was actually tried.
    // ROUND 450 READ THE CHECKPOINT AND IT TAKES THE OTHER BRANCH.
    // `glm5-next.linear_attention.gate_lower_bound = -5.0` is present and finite in
    // GLM-5.3-Flash-Q2.gguf, and llama.cpp's `build_kda_layer` branches on exactly that:
    //
    //   bound set   (ours):  g1 = (f + dt_b) * A ; g1 = sigmoid(-g1) ; g1 *= bound
    //   bound unset:         g1 = softplus(f + dt_b) ; g1 *= A
    //
    // with `A = -exp(a_log)` and the op applying `exp(g1)`. Substituting `A`, the bound-set
    // form is `exp(bound * sigmoid(exp(a_log) * (f + dt_b)))` -- NO softplus anywhere, and the
    // decay is floored at `exp(bound)`, which is what "gate lower bound" names.
    //
    // THIS IS ALSO THE LIKELIEST ANSWER TO THE RESIDUAL COLLAPSE recorded above. With
    // `exp(a_log) ~ 4.6` and `f + dt_b ~ -0.8`, the softplus form gives a decay of 0.08 -- the
    // state wiped every step, which is what was measured. This form gives
    // `exp(-5 * sigmoid(-3.68)) = exp(-0.125) = 0.88`: a block that forgets slowly, which is
    // what a delta net is for. UNVERIFIED against the model's own activations -- the rms has
    // not been re-measured since any of rounds 448-450.
    let decay: Vec<f64> = match gate_lower_bound {
        Some(bound) => dt
            .iter()
            .map(|&z| (bound * sigmoid(a_log.exp() * z)).exp())
            .collect(),
        None => dt.iter().map(|&z| (-(a_log.exp()) * softplus(z)).exp()).collect(),
    };

    // S <- S * decay, ON THE KEY AXIS.
    //
    // ROUND 448 fixed this: it read `decay[c]`, decaying the VALUE axis. The axis is settled by
    // the delta rule itself and by an independent implementation, and both say `r`:
    //
    //   * This file's own `one_step_with_full_beta_reproduces_v_at_k` fixes the roles -- with
    //     `k = e_0` and beta 1 the write lands in `state[0][..] = v`, and reading with `q = e_0`
    //     returns it, so `r` is the key/query axis and `c` the value axis. The gated delta rule
    //     decays per KEY channel, which is `r`.
    //   * llama.cpp's `ggml_compute_forward_gated_delta_net` (ggml-cpu/ops.cpp) stores the state
    //     transposed, `s_out[j*S_v + i] = S[i][j]`, and multiplies `s_out[j*S_v + i]` by
    //     `exp(g[i])` -- so `S[i][j] *= exp(g[i])`, decaying the same index `i` that it then
    //     contracts with `k`. Its gate tensor is per-key-channel (`src_g->ne[0] == S_v`), which
    //     is what makes the op take the KDA arm at all.
    //
    // Decaying `c` instead shrank the value axis uniformly while the key axis never decayed, so
    // the recurrence was not a delta net: the stored association never aged, and the magnitude
    // of every read fell at the same rate regardless of which key it was addressed with.
    //
    // THE EXISTING TESTS COULD NOT SEE IT. All three passed `dt` as a uniform vector
    // (`vec![0.3; d]`, `vec![-20.0; d]`, `vec![30.0; d]`), and under a uniform `dt`
    // `decay[r] == decay[c]` for every element, so the two axes are indistinguishable.
    // `the_decay_acts_on_the_key_axis` below is the test that distinguishes them.
    for r in 0..d {
        for c in 0..d {
            state[r][c] *= decay[r];
        }
    }
    // prediction S k  (row-vector times matrix)
    let mut sk = vec![0.0f64; d];
    for c in 0..d {
        let mut acc = 0.0;
        for r in 0..d {
            acc += state[r][c] * k[r];
        }
        sk[c] = acc;
    }
    // delta = beta * (v - S k) ; S += delta (x) k
    for c in 0..d {
        let delta = beta * (v[c] - sk[c]);
        for r in 0..d {
            state[r][c] += delta * k[r];
        }
    }
    // o = S q. THE OUTPUT GATE IS NOT APPLIED HERE.
    //
    // ROUND 449: it was, and `block` then passed the same `gamma` to `gated_rms_norm`, which
    // multiplies by its gate too -- so the output gate was applied TWICE, and the first
    // application also corrupted the norm's own statistics, since the rms was then taken over
    // an already-gated vector. llama.cpp's KDA layer gates ONCE, in the gated norm that follows
    // the recurrence (its `build_kda_layer` is headed "g_a/g_b output gate" and feeds that gate
    // to the norm, not to the recurrence). `gamma` is gone from this signature so the mistake
    // cannot be made again by passing it.
    // ROUND 454: THE OUTPUT SCALE, `1/sqrt(d)`, found by an ORACLE rather than by reading.
    //
    // llama.cpp's op applies it on the read and nowhere else:
    //   const float scale = 1.0f / sqrtf((float) S_v);   // ops.cpp:11372
    //   attn_data[j] = sum * scale;                       // ops.cpp:11480
    //
    // Rounds 448-453 read this function against that one SIX TIMES and never saw it: the scale
    // is declared 100 lines above the loop that uses it, outside the arithmetic a reader
    // compares. The numerical oracle found it in one run.
    //
    // WHY NOTHING HAD CAUGHT IT, and why the effect is LARGE rather than cosmetic.
    //
    // [`block`] feeds this output to [`gated_rms_norm`], which divides by the rms, so the
    // natural guess is that the scale cancels. MEASURED, IT DOES NOT: adding it moved the
    // residual rms at block 44 from 2.0528 to 0.9623 and the emitted token from 39706 to 26596.
    //
    // The mechanism is the norm's EPSILON. `gated_rms_norm` divides by `sqrt(mean(o^2) + eps)`;
    // shrinking `o` by `1/sqrt(128)` divides `mean(o^2)` by 128, which at this block's output
    // magnitudes drops it BELOW `rms_norm_eps = 1e-5`. Past that point the epsilon dominates the
    // denominator and the norm stops normalising -- so a factor that would cancel in exact
    // arithmetic does not cancel here.
    //
    // OPEN: upstream's own output norm also sees a scaled input, so this regime may be correct
    // rather than a second bug. Establishing that needs `build_kda_layer`'s output-norm epsilon
    // read against this one. UNVERIFIED as of round 454.
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0f64; d];
    for c in 0..d {
        let mut acc = 0.0;
        for r in 0..d {
            acc += state[r][c] * q[r];
        }
        out[c] = acc * scale;
    }
    out
}

#[cfg(test)]
mod tests {

    /// ROUND 459: the o_norm weight must actually reach the output.
    ///
    /// Both drivers passed `vec![1.0; head_dim]` here for sixteen rounds while
    /// `kda_o_norm.weight` sat in the checkpoint unread. Ones are a valid weight
    /// vector of the right length, so no shape check and no finiteness check
    /// could notice. This is the control that would have: a non-trivial weight
    /// must change the block's output, and must change it PER CHANNEL.
    #[test]
    fn the_output_norm_weight_is_not_ignored() {
        let heads = 2usize;
        let d = 4usize;
        let p = BlockParams {
            heads,
            head_dim: d,
            a_log: vec![0.3, -0.2],
            conv_q: vec![[0.5, 0.25, 0.125, 0.0625]; heads * d],
            conv_k: vec![[0.4, 0.3, 0.2, 0.1]; heads * d],
            conv_v: vec![[0.7, 0.2, 0.1, 0.0]; heads * d],
            dt_bias: vec![0.1; heads * d],
            eps: 1e-5,
            gate_lower_bound: Some(-5.0),
        };
        let n = heads * d;
        let q: Vec<f64> = (0..n).map(|i| 0.1 + i as f64 * 0.03).collect();
        let k: Vec<f64> = (0..n).map(|i| 0.2 - i as f64 * 0.02).collect();
        let v: Vec<f64> = (0..n).map(|i| 0.5 + i as f64 * 0.05).collect();
        let gate: Vec<f64> = vec![0.2; n];
        let ogate: Vec<f64> = vec![0.6; n];
        let beta: Vec<f64> = vec![0.8; heads];

        let run = |onw: &[f64]| {
            block(&p, &q, &k, &v, &gate, 1, onw, &ogate, &beta,
                  &mut KdaState::new(heads, d))
        };
        let ones = run(&vec![1.0; d]);
        // A weight that differs PER CHANNEL, so a bug that collapses it to a
        // scalar is caught as well as one that drops it entirely.
        let weighted = run(&[0.5, 2.0, 1.5, 0.25]);

        assert_eq!(ones.len(), weighted.len());
        assert!(ones.iter().all(|v| v.is_finite()) && weighted.iter().all(|v| v.is_finite()));
        let moved = ones.iter().zip(&weighted).filter(|(a, b)| (*a - *b).abs() > 1e-12).count();
        assert_eq!(moved, ones.len(),
            "EVERY output channel must move when the o_norm weight changes; {moved} of {} did",
            ones.len());
        // Channel 2 is weighted 1.5 and channel 3 is 0.25, so their RATIO against
        // the unweighted run must differ -- a single scalar factor would not.
        let r2 = weighted[2] / ones[2];
        let r3 = weighted[3] / ones[3];
        assert!((r2 - r3).abs() > 1e-9,
            "the weight must act PER CHANNEL, but channel 2 and 3 scaled alike ({r2} vs {r3})");
    }
    use super::*;

    fn vecs(d: usize, base: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let q = (0..d).map(|i| base + i as f64 * 0.01).collect();
        let k = (0..d).map(|i| 1.0 - i as f64 * 0.005).collect();
        let v = (0..d).map(|i| 0.5 * i as f64).collect();
        let dt = vec![0.3; d];
        let g = vec![1.0; d];
        (q, k, v, dt, g)
    }

    /// A step is a pure function of its inputs: same state, same vectors, same output.
    #[test]
    fn the_step_is_deterministic() {
        let d = 8;
        let (q, k, v, dt, g) = vecs(d, 0.2);
        let mut a = new_state(d);
        let mut b = new_state(d);
        let oa = step(&mut a, &q, &k, &v, 0.1, &dt, 0.7, None);
        let ob = step(&mut b, &q, &k, &v, 0.1, &dt, 0.7, None);
        assert_eq!(oa, ob);
        assert_eq!(a, b);
    }

    /// THE DELTA RULE'S DEFINING PROPERTY: with beta = 1, the state after writing `v` reproduces `v` at
    /// `k` -- i.e. `(S k) == v` for that key. A recurrence that merely accumulated `v (x) k` would fail.
    #[test]
    fn one_step_with_full_beta_reproduces_v_at_k() {
        let d = 6;
        let k: Vec<f64> = (0..d).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let v: Vec<f64> = (0..d).map(|i| (i as f64 + 1.0) * 0.5).collect();
        let q = k.clone();
        let dt = vec![-20.0; d]; // softplus -> ~0, so decay -> 1: no forgetting
        let g = vec![1.0; d];
        let mut s = new_state(d);
        step(&mut s, &q, &k, &v, 0.0, &dt, 1.0, None);
        // reading with q == k gives the stored value
        // a_log is the DECAY RATE: 0.0 for the read, not INFINITY (which wipes the state first)
        let read = step(&mut s, &q, &k, &vec![0.0; d], 0.0, &dt, 0.0, None);
        // ROUND 454: the expectation carries the `1/sqrt(d)` OUTPUT SCALE that `step` now applies,
        // matching llama.cpp's op (ops.cpp:11372, 11480). The assertion is unchanged in intent --
        // reading with q == k returns the stored value -- and the factor is DERIVED from upstream,
        // not chosen to make the test pass. The tolerance is untouched.
        let scale = 1.0 / (d as f64).sqrt();
        for c in 0..d {
            // 1e-6: even at dt = -20 the per-channel decay is exp(-softplus(-20)) = 1 - 2e-9, so a full wipe
            // costs ~2e-9 * |v| -- above a 1e-9 tolerance and far below any real error.
            let want = v[c] * scale;
            assert!((read[c] - want).abs() < 1e-6, "read[{c}]={} want {}", read[c], want);
        }
    }

    /// ROUND 453. THE TEST THE CARRIED STATE EXISTS FOR, and it was impossible to write before
    /// this round: a sequence evaluated in ONE call must equal the same sequence evaluated ONE
    /// TOKEN AT A TIME with the state threaded through. That is exactly the decode case, and it
    /// is the only check that proves BOTH carried pieces -- the conv history and the per-head
    /// memory matrices. Threading only the conv history fails here, because the recurrence's
    /// state was also being rebuilt on every call.
    ///
    /// The taps are deliberately NON-TRIVIAL: with `[1,0,0,0]` the convolution never reaches
    /// back in time and the test would pass with no history at all.
    #[test]
    fn a_sequence_in_one_call_equals_one_token_at_a_time() {
        let (heads, d, tokens) = (2usize, 4usize, 5usize);
        let n = tokens * heads * d;
        let taps = vec![[0.6, 0.3, -0.2, 0.1]; heads * d];
        let params = BlockParams {
            heads,
            head_dim: d,
            a_log: vec![0.4; heads],
            conv_q: taps.clone(),
            conv_k: taps.clone(),
            conv_v: taps,
            dt_bias: vec![-0.5; heads * d],
            eps: 1e-5,
            gate_lower_bound: Some(-5.0),
        };
        let q: Vec<f64> = (0..n).map(|i| 0.2 + (i % 7) as f64 * 0.11).collect();
        let k: Vec<f64> = (0..n).map(|i| 0.9 - (i % 5) as f64 * 0.17).collect();
        let v: Vec<f64> = (0..n).map(|i| -0.3 + (i % 4) as f64 * 0.23).collect();
        let gate: Vec<f64> = (0..n).map(|i| 0.1 * ((i % 3) as f64 - 1.0)).collect();
        let ogate: Vec<f64> = (0..n).map(|i| 0.7 + (i % 2) as f64 * 0.4).collect();
        let onw = vec![1.0f64; d];
        let beta: Vec<f64> = (0..tokens * heads).map(|i| 0.3 + (i % 3) as f64 * 0.2).collect();

        let whole = block(&params, &q, &k, &v, &gate, tokens, &onw, &ogate, &beta,
                          &mut KdaState::new(heads, d));

        let w = heads * d;
        let mut st = KdaState::new(heads, d);
        let mut piecewise = Vec::with_capacity(n);
        for t in 0..tokens {
            let sl = |x: &[f64]| x[t * w..(t + 1) * w].to_vec();
            let one = block(&params, &sl(&q), &sl(&k), &sl(&v), &sl(&gate), 1, &onw, &sl(&ogate),
                            &beta[t * heads..(t + 1) * heads], &mut st);
            piecewise.extend_from_slice(&one);
        }

        assert_eq!(whole.len(), piecewise.len());
        let worst = whole.iter().zip(&piecewise).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(
            worst < 1e-12,
            "one call and {tokens} single-token calls must agree, worst |diff| = {worst:.3e} -- \
             the carried state is incomplete"
        );
        // NEGATIVE CONTROL: without the carry, the two must DISAGREE. Without this assertion the
        // agreement above could hold for a fixture where the history never mattered, and the
        // test would pass on a block that still rebuilt its state every call.
        let mut fresh = Vec::with_capacity(n);
        for t in 0..tokens {
            let sl = |x: &[f64]| x[t * w..(t + 1) * w].to_vec();
            let one = block(&params, &sl(&q), &sl(&k), &sl(&v), &sl(&gate), 1, &onw, &sl(&ogate),
                            &beta[t * heads..(t + 1) * heads], &mut KdaState::new(heads, d));
            fresh.extend_from_slice(&one);
        }
        let ctl = whole.iter().zip(&fresh).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(
            ctl > 1e-6,
            "negative control failed: discarding the state changed nothing ({ctl:.3e}), so the \
             equivalence assertion above proves nothing about the carry"
        );
        // GUARD: the fixture must actually exercise the history. If every output were identical
        // across tokens the agreement above would be vacuous.
        let spread = whole.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            - whole.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread > 1e-6, "degenerate fixture: the block's outputs barely vary ({spread:.3e})");
    }

    /// ROUND 450. THE TWO DECAY FORMS ARE NOT APPROXIMATIONS OF EACH OTHER, and this checkpoint
    /// asks for the one this file did not implement. `glm5-next.linear_attention.gate_lower_bound`
    /// is `-5.0` in GLM-5.3-Flash-Q2, and llama.cpp branches on that key: with it set the gate is
    /// `sigmoid` of the scaled pre-activation with NO softplus, floored at `exp(bound)`.
    ///
    /// The numbers pinned here are the ones the `a_log` note in this file chased for rounds: at
    /// `a_log = 1.53` (the checkpoint's mean) and `dt = -0.8`, the softplus form decays to 0.08 --
    /// the state wiped every step, which is what was measured as a collapse -- while the
    /// bound form decays to 0.88, a block that forgets slowly. An order of magnitude apart, from
    /// one metadata key.
    #[test]
    fn the_gate_lower_bound_form_is_not_the_softplus_form() {
        let d = 2;
        let a_log = 1.53f64;
        let dt = vec![-0.8f64; d];
        let k: Vec<f64> = (0..d).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let v = vec![1.0f64; d];

        // Write once with no decay, then take one decaying step with each form and read back.
        let decayed = |bound: Option<f64>| -> f64 {
            let mut s = new_state(d);
            step(&mut s, &k, &k, &v, 0.0, &vec![-40.0; d], 1.0, None);
            let read = step(&mut s, &k, &k, &vec![0.0; d], a_log, &dt, 0.0, bound);
            read[0]
        };
        let softplus_form = decayed(None);
        let bound_form = decayed(Some(-5.0));

        // exp(-exp(1.53) * softplus(-0.8)) = exp(-4.618 * 0.3711) = 0.1797 ... per step, and the
        // read applies the decay once, so the stored 1.0 comes back scaled by it.
        assert!(
            (softplus_form - (-(a_log.exp()) * softplus(-0.8)).exp() / (d as f64).sqrt()).abs() < 1e-12,
            "softplus form drifted: {softplus_form}"
        );
        // exp(-5 * sigmoid(exp(1.53) * -0.8)) = exp(-5 * 0.00976) = 0.9524
        assert!(
            (bound_form - (-5.0 * sigmoid(a_log.exp() * -0.8)).exp() / (d as f64).sqrt()).abs() < 1e-12,
            "bound form drifted: {bound_form}"
        );
        // THE POINT: they are far apart, so passing the wrong one is not a rounding question.
        assert!(
            bound_form > softplus_form * 3.0,
            "the two forms must differ by far more than noise: bound {bound_form} vs softplus {softplus_form}"
        );
    }

    /// ROUND 449. THE OUTPUT GATE IS APPLIED EXACTLY ONCE. It used to be applied twice -- once
    /// inside `step` and again by the `gated_rms_norm` that `block` fed the same vector to --
    /// and the first application also corrupted the norm, whose rms was then taken over an
    /// already-gated vector. With a uniform gate of 2 the block's output must scale by exactly
    /// 2 relative to a gate of 1, not by 4; and because the norm is scale-invariant in its
    /// input, a double gate inside `step` would have shown up as no change at all, which is why
    /// the test asserts the RATIO against an ungated run rather than an absolute value.
    #[test]
    fn the_output_gate_is_applied_exactly_once() {
        let (heads, d, tokens) = (2usize, 4usize, 3usize);
        let n = tokens * heads * d;
        let params = BlockParams {
            heads,
            head_dim: d,
            a_log: vec![0.5; heads],
            conv_q: vec![[1.0, 0.0, 0.0, 0.0]; heads * d],
            conv_k: vec![[1.0, 0.0, 0.0, 0.0]; heads * d],
            conv_v: vec![[1.0, 0.0, 0.0, 0.0]; heads * d],
            dt_bias: vec![0.0; heads * d],
            eps: 1e-5,
            gate_lower_bound: None,
        };
        let proj: Vec<f64> = (0..n).map(|i| 0.1 + (i % 7) as f64 * 0.05).collect();
        let gate_proj = vec![-1.0; n];
        let o_norm_w = vec![1.0; d];

        let one = block(&params, &proj, &proj, &proj, &gate_proj, tokens, &o_norm_w, &vec![1.0; n], &vec![0.8; tokens * heads], &mut KdaState::new(heads, d));
        let two = block(&params, &proj, &proj, &proj, &gate_proj, tokens, &o_norm_w, &vec![2.0; n], &vec![0.8; tokens * heads], &mut KdaState::new(heads, d));
        let mut nonzero = 0usize;
        for i in 0..n {
            if one[i].abs() > 1e-12 {
                nonzero += 1;
                assert!(
                    (two[i] - 2.0 * one[i]).abs() < 1e-9 * one[i].abs().max(1.0),
                    "a gate of 2 must scale the output by 2, not {}: one[{i}]={} two[{i}]={}",
                    two[i] / one[i],
                    one[i],
                    two[i]
                );
            }
        }
        assert!(nonzero > n / 2, "degenerate fixture: only {nonzero} of {n} outputs are nonzero");
    }

    /// ROUND 448. THE AXIS TEST the suite lacked. Every other test here passes a UNIFORM `dt`,
    /// under which `decay[r] == decay[c]` and the two axes cannot be told apart -- which is how
    /// `step` came to decay the value axis instead of the key axis and nothing caught it.
    ///
    /// The construction: write `v` at `k = e_0` with no decay, then take ONE step whose `dt`
    /// decays channel 0 heavily and leaves channel 1 alone. The association lives at key index 0,
    /// so decaying the KEY axis must destroy it. Were the decay on the value axis, element 0 of
    /// the read would fall and element 1 would survive instead -- the mirror image.
    #[test]
    fn the_decay_acts_on_the_key_axis() {
        let d = 4;
        let k: Vec<f64> = (0..d).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
        let v: Vec<f64> = vec![1.0; d];
        let g = vec![1.0; d];
        let no_decay = vec![-20.0; d]; // softplus ~ 0, decay ~ 1
        let mut s = new_state(d);
        step(&mut s, &k, &k, &v, 0.0, &no_decay, 1.0, None);

        // Heavy decay on key channel 0 only.
        let mut dt = vec![-20.0; d];
        dt[0] = 30.0;
        // beta 0 so the step only decays and reads; q = e_0 addresses the stored association.
        let read = step(&mut s, &k, &k, &vec![0.0; d], 0.0, &dt, 0.0, None);
        for c in 0..d {
            assert!(
                read[c].abs() < 1e-6,
                "decaying key channel 0 must destroy an association stored at k = e_0, \
                 but read[{c}] = {}",
                read[c]
            );
        }

        // The mirror: heavy decay on key channel 1 leaves an association at key 0 intact.
        let mut s2 = new_state(d);
        step(&mut s2, &k, &k, &v, 0.0, &no_decay, 1.0, None);
        let mut dt2 = vec![-20.0; d];
        dt2[1] = 30.0;
        let read2 = step(&mut s2, &k, &k, &vec![0.0; d], 0.0, &dt2, 0.0, None);
        // ROUND 454: same `1/sqrt(d)` output scale as above; the axis property is unchanged.
        let scale2 = 1.0 / (d as f64).sqrt();
        for c in 0..d {
            assert!(
                (read2[c] - v[c] * scale2).abs() < 1e-6,
                "decaying an UNRELATED key channel must not touch the association: \
                 read2[{c}] = {} want {}",
                read2[c],
                v[c]
            );
        }
    }

    /// A LARGE positive dt means heavy decay: the state is wiped, so the read is ~0.
    #[test]
    fn a_large_dt_decays_the_state_towards_zero() {
        let d = 4;
        let (q, k, v, _, g) = vecs(d, 1.0);
        let dt_hi = vec![30.0; d];
        let mut s = new_state(d);
        step(&mut s, &q, &k, &v, 0.0, &vec![-20.0; d], 1.0, None);
        let before: f64 = s.iter().flatten().map(|x| x.abs()).sum();
        step(&mut s, &q, &k, &vec![0.0; d], 0.0, &dt_hi, 0.0, None);
        let after: f64 = s.iter().flatten().map(|x| x.abs()).sum();
        assert!(before > 0.1, "the first step should have written something: {before}");
        assert!(after < before * 1e-6, "heavy decay should wipe the state: {after} vs {before}");
    }
}

// ---------------------------------------------------------------------------------------------
// The pieces around the recurrence. Each is a certified kernel's arithmetic, and each has the
// property GLM 5.3's own tensor shapes imply — tested here rather than assumed.
// ---------------------------------------------------------------------------------------------

/// The 4-tap CAUSAL convolution, on one channel's stream.
///
/// `weights[j]` multiplies `x[t - j]`, with zeros before the start — that is what "causal" means and what
/// the certified `kda_conv` kernel computes (a fixed-radius stencil, which is why it was expressible at
/// all). Returns one output per input position.
pub fn conv4_causal(x: &[f64], weights: &[f64; 4]) -> Vec<f64> {
    (0..x.len())
        .map(|t| {
            let mut acc = 0.0;
            for j in 0..4 {
                if t >= j {
                    acc += weights[j] * x[t - j];
                }
            }
            acc
        })
        .collect()
}

/// A low-rank gate: `sigmoid(W_b W_a x)`, the shape of both the forget gate and the output gate
/// (`kda_f_a [4096,128]` then `kda_f_b [128,8192]`, and the same pair for `g`).
pub fn low_rank_gate(x: &[f64], a: &[Vec<f64>], b: &[Vec<f64>], bias: &[f64]) -> Vec<f64> {
    let hidden: Vec<f64> = a
        .iter()
        .map(|row| row.iter().zip(x).map(|(w, v)| w * v).sum())
        .collect();
    b.iter()
        .enumerate()
        .map(|(i, row)| {
            let z: f64 = row.iter().zip(&hidden).map(|(w, h)| w * h).sum::<f64>() + bias[i];
            1.0 / (1.0 + (-z).exp())
        })
        .collect()
}

/// The gated RMS norm applied at `head_dim` before the output projection: normalise, scale by `w`,
/// then multiply by the gate. `eps` is the model's `attention.layer_norm_rms_epsilon`.
pub fn gated_rms_norm(x: &[f64], w: &[f64], gate: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().zip(w).zip(gate).map(|((v, w), g)| v * inv * w * g).collect()
}

/// Split an `heads * head_dim` vector into per-head slices — GLM's `kda_q` is 8192 outputs for 64 heads
/// of 128, and every piece above works one head at a time.
pub fn split_heads(v: &[f64], heads: usize, head_dim: usize) -> Vec<&[f64]> {
    assert_eq!(v.len(), heads * head_dim, "vector is not heads x head_dim");
    (0..heads).map(|h| &v[h * head_dim..(h + 1) * head_dim]).collect()
}

#[cfg(test)]
mod block_tests {
    use super::*;

    /// The convolution is CAUSAL: an impulse at t=0 reaches only t=0..3, and with the weights reversed it
    /// reproduces them in order. A non-causal stencil would smear backwards and fail this.
    #[test]
    fn the_convolution_is_causal_and_reproduces_its_weights() {
        let w = [0.5, -0.25, 0.125, 0.0625];
        let mut x = vec![0.0f64; 8];
        x[0] = 2.0;
        let y = conv4_causal(&x, &w);
        for j in 0..4 {
            assert!((y[j] - w[j] * 2.0).abs() < 1e-12, "y[{j}]={} want {}", y[j], w[j] * 2.0);
        }
        for j in 4..8 {
            assert!(y[j].abs() < 1e-12, "a causal conv must not reach forward: y[{j}]={}", y[j]);
        }
    }

    /// A gate is a sigmoid: strictly inside (0, 1), monotone in its bias.
    #[test]
    fn the_low_rank_gate_is_bounded_and_monotone_in_its_bias() {
        let x = vec![0.3f64; 4];
        let a = vec![vec![0.1f64; 4]; 2];
        let b = vec![vec![0.2f64; 2]; 3];
        let g0 = low_rank_gate(&x, &a, &b, &[0.0; 3]);
        let g1 = low_rank_gate(&x, &a, &b, &[1.0; 3]);
        for i in 0..3 {
            assert!(g0[i] > 0.0 && g0[i] < 1.0, "gate {i} = {}", g0[i]);
            assert!(g1[i] > g0[i], "raising the bias must raise the gate: {} vs {}", g1[i], g0[i]);
        }
    }

    /// The gated RMS norm normalises: two vectors differing only in SCALE give the same result once the
    /// gate is 1, which is what "RMS" means. And a zero gate zeroes it.
    #[test]
    fn the_gated_rms_norm_is_scale_invariant_until_the_gate() {
        let w = vec![1.0f64; 4];
        let x = vec![1.0f64, 2.0, 3.0, 4.0];
        // eps = 0: scale invariance is EXACT only without it, and with eps = 1e-5 scaling by 7 changes the
        // relative weight of eps by 49, which is a real (and correct) difference rather than a defect.
        let y = gated_rms_norm(&x, &w, &vec![1.0; 4], 0.0);
        let scaled: Vec<f64> = x.iter().map(|v| v * 7.0).collect();
        let z = gated_rms_norm(&scaled, &w, &vec![1.0; 4], 0.0);
        for i in 0..4 {
            assert!((y[i] - z[i]).abs() < 1e-9, "scale invariance broken at {i}: {} vs {}", y[i], z[i]);
        }
        let gated = gated_rms_norm(&x, &w, &vec![0.0; 4], 0.0);
        assert!(gated.iter().all(|v| *v == 0.0));
    }

    /// Splitting is a partition: every element appears once, in order.
    #[test]
    fn split_heads_partitions_the_vector() {
        let v: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let heads = split_heads(&v, 3, 4);
        assert_eq!(heads.len(), 3);
        assert_eq!(heads[0], &[0.0, 1.0, 2.0, 3.0]);
        assert_eq!(heads[2], &[8.0, 9.0, 10.0, 11.0]);
    }
}

/// The weights a KDA block needs, in the layout the certified kernels produce.
pub struct BlockParams {
    pub heads: usize,
    pub head_dim: usize,
    /// per-head log-decay (`kda_a_log`, 64 values)
    pub a_log: Vec<f64>,
    /// conv taps for q, k, v, PER CHANNEL: `kda_{q,k,v}_conv` are `[4, 1, 8192]`, i.e. four taps for each of the
    /// `heads * head_dim` channels -- not one set of taps shared by all of them.
    /// ROUND 456: NEWEST-FIRST, the convention `conv4_causal` uses -- `taps[j]` multiplies
    /// `x[t - j]`. This is the REVERSE of `kda_*_conv.weight`'s stored order, where ggml's
    /// `c[0]` multiplies the oldest element of the window. A loader must reverse; both orders
    /// produce a plausible convolution, so only the oracle settles it.
    pub conv_q: Vec<[f64; 4]>,
    pub conv_k: Vec<[f64; 4]>,
    pub conv_v: Vec<[f64; 4]>,
    /// per-channel time bias (`kda_dt_bias`, 8192)
    pub dt_bias: Vec<f64>,
    /// per-head write strength. `kda_beta` is `[4096, 64]` (per channel x head); this takes one value per head,
    /// which is what the recurrence uses -- see the note in the commit about not yet having settled how the
    /// 4096 rows reduce to a head.
    pub eps: f64,
    /// ROUND 450: `glm5-next.linear_attention.gate_lower_bound`. `-5.0` in GLM-5.3-Flash-Q2,
    /// which selects the sigmoid decay form rather than the softplus one -- see [`step`].
    /// `None` only for a checkpoint that omits the key.
    pub gate_lower_bound: Option<f64>,
}

/// ONE KDA block, over a token sequence.
///
/// The composition the goal names: conv on q/k/v, the low-rank gates, the per-head delta recurrence, and the
/// gated norm at `head_dim`. Every piece is a certified kernel's arithmetic and this function is the loop that
/// ties them together, so a forward pass has one place to call instead of nine.
///
/// `q_proj`, `k_proj`, `v_proj` and `gate_proj` are the post-projection, pre-head vectors of length
/// `heads * head_dim`, one row per token. Returns the same shape.
/// The epsilon llama.cpp uses for the q/k L2 norm before the KDA recurrence (`l2_eps` in
/// `build_kda_layer`). Inside the sum, not outside -- see [`l2_norm`].
pub const L2_EPS: f64 = 1e-6;

/// ROUND 452: `beta` is now a PER-TOKEN PER-HEAD slice of length `tokens * heads`, laid out
/// `[token][head]`, not a constant per head. Upstream computes `beta = sigmoid(ssm_beta . x)`
/// and reshapes to `[1, n_head_kda, n_tokens, n_seqs]`; `kda_beta` is `[4096, 64]` -- a
/// projection from the hidden state, which is why it never fitted in [`BlockParams`].
///
/// The caller projects, exactly as it already does for `q_proj`/`k_proj`/`v_proj`/`gate_proj`.
/// There is deliberately NO fallback to a constant: every measurement before this round ran on
/// a hand-chosen placeholder write strength, and a default would let that happen again silently.
/// THE STATE A KDA BLOCK CARRIES BETWEEN CALLS (round 453).
///
/// llama.cpp's `build_kda_conv1d` concatenates the previous `d_conv - 1` conv states onto the
/// time axis before `ggml_ssm_conv`, and the recurrence's `ssm` state is carried the same way.
/// This block used to zero-pad the convolution and rebuild the head matrices on every call,
/// which is EQUIVALENT for one call over a whole sequence starting at position zero and WRONG
/// for decode, where each call advances the sequence by one token.
///
/// `conv_*[ch][j]` is channel `ch`'s projection value at time `t - 1 - j`, so index 0 is the
/// most recent. The history holds the conv's INPUT, not its output, matching upstream, which
/// concatenates states with the incoming projection and then convolves.
#[derive(Clone, Debug, PartialEq)]
pub struct KdaState {
    pub conv_q: Vec<[f64; 3]>,
    pub conv_k: Vec<[f64; 3]>,
    pub conv_v: Vec<[f64; 3]>,
    pub heads: Vec<HeadState>,
}

impl KdaState {
    /// A fresh state: no conv history and empty memory matrices. Numerically identical to the
    /// zero-padding this replaces, which is why a from-position-zero run is unaffected.
    pub fn new(heads: usize, head_dim: usize) -> Self {
        let channels = heads * head_dim;
        Self {
            conv_q: vec![[0.0; 3]; channels],
            conv_k: vec![[0.0; 3]; channels],
            conv_v: vec![[0.0; 3]; channels],
            heads: (0..heads).map(|_| new_state(head_dim)).collect(),
        }
    }
}

pub fn block(params: &BlockParams, q_proj: &[f64], k_proj: &[f64], v_proj: &[f64], gate_proj: &[f64], tokens: usize, o_norm_w: &[f64], out_gate: &[f64], beta: &[f64], state: &mut KdaState) -> Vec<f64> {
    let d = params.head_dim;
    assert_eq!(q_proj.len(), tokens * params.heads * d);
    assert_eq!(beta.len(), tokens * params.heads, "beta is per token per head: expected {} got {}", tokens * params.heads, beta.len());
    let channels = params.heads * d;
    assert_eq!(state.conv_q.len(), channels, "conv state is per channel: expected {channels}");
    assert_eq!(state.heads.len(), params.heads, "one memory matrix per head");
    let mut out = vec![0.0f64; tokens * params.heads * d];

    // the convolutions are per CHANNEL across TIME, so they run over the flattened sequence.
    // ROUND 453: positions before the start of THIS call read the carried history instead of
    // zero. `hist[channel][j - t - 1]` is the value at time `t - j` when `t - j < 0`.
    let conv = |x: &[f64], w: &[[f64; 4]], hist: &[[f64; 3]]| -> Vec<f64> {
        let mut y = vec![0.0f64; x.len()];
        for ch in 0..x.len() {
            // this CHANNEL's own four taps
            let taps = &w[ch % w.len()];
            let channel = ch % channels;
            let t = ch / channels;
            let mut acc = 0.0;
            for j in 0..4 {
                let val = if t >= j { x[ch - j * channels] } else { hist[channel][j - t - 1] };
                acc += taps[j] * val;
            }
            y[ch] = acc;
        }
        y
    };
    // Shift this call's last three positions into the history, oldest falling off the end.
    // A call shorter than three tokens keeps part of the previous history, which is why this
    // reads from `hist` rather than assuming `tokens >= 3`.
    let advance = |hist: &mut Vec<[f64; 3]>, x: &[f64]| {
        for ch in 0..channels {
            let mut next = [0.0f64; 3];
            for j in 0..3 {
                next[j] = if tokens > j { x[(tokens - 1 - j) * channels + ch] } else { hist[ch][j - tokens] };
            }
            hist[ch] = next;
        }
    };
    // ROUND 449: a SiLU follows the convolution on q, k AND v. llama.cpp's `build_kda_conv1d`
    // does `Xcur = ggml_silu(ctx0, Xcur)` immediately after `ggml_ssm_conv`; this block applied
    // no activation at all, which is an output-changing omission on all three streams.
    let act = |mut y: Vec<f64>| -> Vec<f64> {
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        y
    };
    let qc = act(conv(q_proj, &params.conv_q, &state.conv_q));
    let kc = act(conv(k_proj, &params.conv_k, &state.conv_k));
    let vc = act(conv(v_proj, &params.conv_v, &state.conv_v));
    let kda_tap_layer = if std::env::var_os("DS4_KDA_TAPS").is_some() {
        KDA_TAP_LAYER.load(std::sync::atomic::Ordering::Relaxed)
    } else {
        usize::MAX
    };
    if kda_tap_layer != usize::MAX {
        eprintln!("[kdatap] {kda_tap_layer} qc {:.6}", qc.iter().sum::<f64>());
        eprintln!("[kdatap] {kda_tap_layer} kc {:.6}", kc.iter().sum::<f64>());
        eprintln!("[kdatap] {kda_tap_layer} vc {:.6}", vc.iter().sum::<f64>());
    }
    advance(&mut state.conv_q, q_proj);
    advance(&mut state.conv_k, k_proj);
    advance(&mut state.conv_v, v_proj);

    for t in 0..tokens {
        for h in 0..params.heads {
            let sl = |v: &[f64]| -> Vec<f64> { v[t * params.heads * d + h * d..t * params.heads * d + (h + 1) * d].to_vec() };
            // ROUND 449: q and k are L2-normalised per head before the recurrence, v is not.
            // llama.cpp applies `build_gdn_l2_norm(.., 1e-6)` to Qcur and Kcur only, commented
            // "Match FLA l2 norm". Without it the `S k` prediction runs on an unnormalised
            // scale and the state's magnitude is set by the projections rather than the gate.
            let q = l2_norm(&sl(&qc), L2_EPS);
            let k = l2_norm(&sl(&kc), L2_EPS);
            let v = sl(&vc);
            let dt: Vec<f64> = (0..d).map(|c| gate_proj[t * params.heads * d + h * d + c] + params.dt_bias[h * d + c]).collect();
            // THE OUTPUT GATE, per channel, from `kda_g_a`/`kda_g_b` -- the same values `gated_rms_norm` applies.
            let gamma: Vec<f64> = (0..d).map(|c| out_gate[t * params.heads * d + h * d + c]).collect();
            let o = step(&mut state.heads[h], &q, &k, &v, params.a_log[h], &dt, beta[t * params.heads + h], params.gate_lower_bound);
            if kda_tap_layer != usize::MAX {
                eprintln!("[kdatap] {kda_tap_layer} o {:.6}", o.iter().sum::<f64>());
                let ss: f64 = state.heads[h].iter().flat_map(|r| r.iter()).sum();
                eprintln!("[kdatap] {kda_tap_layer} state {ss:.6}");
                eprintln!("[kdatap] {kda_tap_layer} h{h} o3 {:?}", &o[..3.min(o.len())]);
                eprintln!("[kdatap] {kda_tap_layer} h{h} s3 {:?}", &state.heads[h][0][..3.min(d)]);
            }
            let normed = gated_rms_norm(&o, &o_norm_w[..d], &gamma, params.eps);
            out[t * params.heads * d + h * d..t * params.heads * d + (h + 1) * d].copy_from_slice(&normed);
        }
    }
    if kda_tap_layer != usize::MAX {
        eprintln!("[kdatap] {kda_tap_layer} scan_out {:.6}", out.iter().sum::<f64>());
    }
    out
}

#[cfg(test)]
mod assembly_tests {
    use super::*;

    fn params(heads: usize, d: usize) -> BlockParams {
        BlockParams {
            heads,
            head_dim: d,
            a_log: vec![0.0; heads],
            conv_q: vec![[1.0, 0.0, 0.0, 0.0]; heads * d],
            conv_k: vec![[1.0, 0.0, 0.0, 0.0]; heads * d],
            conv_v: vec![[1.0, 0.0, 0.0, 0.0]; heads * d],
            dt_bias: vec![-20.0; heads * d],
            eps: 0.0,
            gate_lower_bound: None,
        }
    }

    /// THE CROSS-CHECK THAT MATTERS: a ONE-TOKEN block through the composition must equal one call to the
    /// primitive `step` with identity convs and gates. If the assembly drifts from the piece, one of the two
    /// is wrong and this says so without a device.
    #[test]
    fn a_single_token_block_matches_the_primitive_step() {
        let (heads, d) = (2, 4);
        let p = params(heads, d);
        let n = heads * d;
        let q: Vec<f64> = (0..n).map(|i| 0.1 * i as f64).collect();
        let k: Vec<f64> = (0..n).map(|i| 1.0 - 0.05 * i as f64).collect();
        let v: Vec<f64> = (0..n).map(|i| 0.3 * i as f64).collect();
        let g = vec![0.0f64; n];

        let got = block(&p, &q, &k, &v, &g, 1, &vec![1.0; d], &vec![1.0; heads * d], &vec![1.0; heads], &mut KdaState::new(heads, d));

        for h in 0..heads {
            let mut st = new_state(d);
            // ROUND 449: the hand-composed side must compose what `block` composes. The taps are
            // the identity [1,0,0,0], so the convolution is a pass-through -- but a SiLU follows
            // it on all three streams, and q and k are then L2-normalised. Both were added to
            // `block` this round after llama.cpp's `build_kda_conv1d` and `build_kda_layer`;
            // leaving them out here would make the test assert that `block` still has the bugs.
            // The ASSERTION is unchanged -- block equals the primitives composed by hand.
            let qa: Vec<f64> = q[h * d..(h + 1) * d].iter().map(|&z| silu(z)).collect();
            let ka: Vec<f64> = k[h * d..(h + 1) * d].iter().map(|&z| silu(z)).collect();
            let va: Vec<f64> = v[h * d..(h + 1) * d].iter().map(|&z| silu(z)).collect();
            let o = step(&mut st, &l2_norm(&qa, L2_EPS), &l2_norm(&ka, L2_EPS), &va,
                         0.0, &vec![-20.0; d], 1.0, None);
            let want = gated_rms_norm(&o, &vec![1.0; d], &vec![1.0; d], 0.0);
            for c in 0..d {
                assert!((got[h * d + c] - want[c]).abs() < 1e-9, "head {h} channel {c}: {} vs {}", got[h * d + c], want[c]);
            }
        }
    }

    /// The block's output has the block's shape, and it is deterministic.
    #[test]
    fn the_block_has_its_shape_and_is_deterministic() {
        let (heads, d, tokens) = (2, 4, 3);
        let p = params(heads, d);
        let n = tokens * heads * d;
        let x: Vec<f64> = (0..n).map(|i| ((i % 7) as f64) * 0.1).collect();
        let a = block(&p, &x, &x, &x, &vec![0.0; n], tokens, &vec![1.0; d], &vec![1.0; n], &vec![1.0; tokens * heads], &mut KdaState::new(heads, d));
        let b = block(&p, &x, &x, &x, &vec![0.0; n], tokens, &vec![1.0; d], &vec![1.0; n], &vec![1.0; tokens * heads], &mut KdaState::new(heads, d));
        assert_eq!(a.len(), n);
        assert_eq!(a, b);
    }
}

#[cfg(test)]
mod regression {
    //! One test per bug this module has actually had.
    use super::*;

    fn params_with(taps: Vec<[f64; 4]>, heads: usize, d: usize) -> BlockParams {
        BlockParams {
            heads,
            head_dim: d,
            a_log: vec![0.0; heads],
            conv_q: taps.clone(),
            conv_k: taps.clone(),
            conv_v: taps,
            dt_bias: vec![0.0; heads * d],
            eps: 0.0,
            gate_lower_bound: None,
        }
    }

    /// BUG (iteration 191): the conv was ONE set of taps shared by every channel. `kda_*_conv` is [4, 1, 8192] -- four
    /// taps for EACH channel -- so varying the taps per channel must change the output. A shared-taps implementation
    /// ignores all but the first and this test fails.
    #[test]
    fn the_conv_uses_each_channel_s_own_taps() {
        let (heads, d) = (1, 4);
        let n = heads * d;
        // THREE TOKENS, because with one position the conv's higher taps and the carried state cannot contribute:
        // `taps[j]` applies only when `ch >= j * heads * d`, and the state starts at zero. My first fixture used one
        // token and both tests failed for that reason alone.
        let toks = 3usize;
        // NON-ZERO k and v: with zeros the attention contributes nothing, both runs return the normalised x, and the
        // test passes or fails for a reason unrelated to the conv. (My first fixture used zeros and got NaN then 1.0.)
        let x: Vec<f64> = (0..n * toks).map(|i| 0.3 + (i % 5) as f64 * 0.1).collect();
        let k: Vec<f64> = (0..n * toks).map(|i| 0.7 - (i % 3) as f64 * 0.4).collect();
        let v: Vec<f64> = (0..n * toks).map(|i| 0.5 + (i % 4) as f64 * -0.2).collect();
        let onw = vec![1.0f64; d];
        let gate = vec![0.2f64; n * toks];
        let ogate = vec![1.0f64; n * toks];

        // uniform taps: every channel the same
        let uniform = vec![[1.0, 0.2, 0.0, 0.0]; n];
        let a = block(&params_with(uniform, heads, d), &x, &k, &v, &gate, toks, &onw, &ogate, &vec![0.5; toks * heads], &mut KdaState::new(heads, d));

        // per-channel taps: channel 0 keeps [1,0.2,...], the rest get a much larger second tap
        let mut varying = vec![[1.0, 0.2, 0.0, 0.0]; n];
        for (c, tap) in varying.iter_mut().enumerate().skip(1) {
            tap[1] = 0.9 + c as f64 * 0.1;
        }
        let b = block(&params_with(varying, heads, d), &x, &k, &v, &gate, toks, &onw, &ogate, &vec![0.5; toks * heads], &mut KdaState::new(heads, d));

        // with the SAME x and only the taps differing, the outputs must differ: the conv must be reading per channel
        let differ = a.iter().zip(&b).any(|(p, q)| (p - q).abs() > 1e-12);
        assert!(
            differ,
            "changing the per-channel taps did not change the output -- the conv is using ONE set of taps for all \
             channels, which is the bug iteration 191 fixed (a={a:?} b={b:?})"
        );
    }

    /// BUG (iteration 190-194): every KDA constant was stubbed. `a_log` reaching `step` must change the decay, so a
    /// block with `a_log = 0` and one with `a_log = 5` must differ on the same input.
    #[test]
    fn a_log_reaches_the_decay() {
        let (heads, d) = (1, 4);
        let n = heads * d;
        // TWO TOKENS at least: the state starts at zero, so a_log can only matter once something is in it.
        let toks = 2usize;
        let x: Vec<f64> = (0..n * toks).map(|i| 0.5 + (i % 4) as f64 * 0.1).collect();
        let k: Vec<f64> = (0..n * toks).map(|i| 0.7 - (i % 3) as f64 * 0.4).collect();
        let v: Vec<f64> = (0..n * toks).map(|i| 0.5 + (i % 3) as f64 * -0.2).collect();
        let onw = vec![1.0f64; d];
        // a NON-ZERO gate so `dt` is non-zero and the decay actually depends on a_log
        let gate = vec![0.5f64; n * toks];
        let ogate = vec![1.0f64; n * toks];
        let taps = vec![[1.0, 0.0, 0.0, 0.0]; n];

        let mut p0 = params_with(taps.clone(), heads, d);
        p0.a_log = vec![0.0];
        let mut p5 = params_with(taps, heads, d);
        p5.a_log = vec![5.0];

        let a = block(&p0, &x, &k, &v, &gate, toks, &onw, &ogate, &vec![0.5; toks * heads], &mut KdaState::new(heads, d));
        let b = block(&p5, &x, &k, &v, &gate, toks, &onw, &ogate, &vec![0.5; toks * heads], &mut KdaState::new(heads, d));
        assert!(
            a.iter().zip(&b).any(|(p, q)| (p - q).abs() > 1e-12),
            "a_log had no effect on the block -- the constant is being ignored (a={a:?} b={b:?})"
        );
    }
}

/// THE OUTPUT GATE COMES IN TWO SHAPES, and the shape says which model it is.
///
/// GLM factorises it (`kda_g_a` + `kda_g_b`, low-rank through a hidden width the tensor itself
/// declares) and Kimi applies ONE matrix (`ssm_g`, direct). Carrying it as an enum means the
/// caller resolves the naming once and [`kda_n`] never guesses.
pub enum KdaOutGate<'a> {
    /// One matrix, `[heads * head_dim, d]`, read as `w[r * d + c]`.
    Direct(&'a [f32]),
    /// `a` is `[hidden, d]` and `b` is `[heads * head_dim, hidden]`; `hidden` comes from
    /// `a.len() / d`, never a constant.
    LowRank { a: &'a [f32], b: &'a [f32] },
}

/// THE WEIGHTS OF ONE LINEAR-ATTENTION BLOCK, borrowed, in the file's own layouts.
///
/// Every plane is passed as it was dequantised. [`kda_n`] owns the two readings that are easy to
/// get wrong and documented traps -- the conv tap ORDER and the per-head beta projection -- so
/// that exactly one place in the tree knows them. Before round 482 both lived, duplicated, in
/// `examples/prefill_kda.rs` and `examples/glm53_block0.rs`.
pub struct KdaWeights<'a> {
    /// `kda_norm` / the block's input RMS weight, `d` wide.
    pub attn_norm: &'a [f32],
    /// `kda_q` / `kda_k` / `kda_v`, each `[heads * head_dim, d]` read as `w[r * d + c]`.
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    /// `kda_{q,k,v}_conv`, each `[4, 1, channels]` stored TAP-MAJOR: `raw[c * 4 + j]`.
    pub q_conv: &'a [f32],
    pub k_conv: &'a [f32],
    pub v_conv: &'a [f32],
    /// Already `-exp(A_log)` as the file stores it (round 464), one per head.
    pub a_log: &'a [f32],
    /// `kda_dt_bias`, one per channel.
    pub dt_bias: &'a [f32],
    /// `kda_beta`, `[d, heads]` read as `w[h * d + c]` -- round 452 found it read transposed, in
    /// bounds under both readings, which is why the layout is spelled out here.
    pub beta: &'a [f32],
    /// The f-gate pair: `f_a` is `[hidden, d]`, `f_b` is `[heads * head_dim, hidden]`.
    pub f_a: &'a [f32],
    pub f_b: &'a [f32],
    /// `kda_o_norm`, `head_dim` wide. Round 459: it sat in the checkpoint unread for sixteen
    /// rounds while a vector of ones stood in for it.
    pub o_norm: &'a [f32],
    pub out_gate: KdaOutGate<'a>,
    /// `kda_output`, `[d, heads * head_dim]` read as `w[r * width + c]`.
    pub output: &'a [f32],
}

/// THE CONV TAPS, in the order [`conv4_causal`] wants.
///
/// `kda_*_conv` is `[4, 1, channels]` tap-major, and ggml's `ggml_ssm_conv` multiplies the OLDEST
/// window element by `c[0]` while `conv4_causal` multiplies the CURRENT token by `w[0]`. So the
/// four taps of each channel are reversed here. ROUND 456 settled the direction with an oracle
/// because both orders produce a plausible convolution and neither is detectable from the output
/// alone.
pub fn kda_conv_taps(raw: &[f32], channels: usize) -> Vec<[f64; 4]> {
    assert_eq!(raw.len(), 4 * channels, "conv plane is {} not 4 x {channels}", raw.len());
    (0..channels)
        .map(|c| {
            [
                raw[c * 4 + 3] as f64,
                raw[c * 4 + 2] as f64,
                raw[c * 4 + 1] as f64,
                raw[c * 4] as f64,
            ]
        })
        .collect()
}

/// THE LINEAR-ATTENTION BLOCK FROM A HIDDEN STATE TO ITS OUTPUT, over a token sequence.
///
/// The counterpart of `mla_block::mla_n` for the other half of these checkpoints, and the reason
/// round 482 exists: `block` below is oracle-verified and its state carry is tested, but the
/// ASSEMBLY that turns a hidden state into `block`'s arguments lived only inside two examples, so
/// no engine could call it and no test could reach it.
///
/// `state` is carried: `xs` may be a whole prefill or a single decode token, and N single-token
/// calls on one state must equal one N-token call. That is a property of the assembly as much as
/// of `block` -- the assembly recomputes the input norm, four projections, the f-gate, beta and
/// the output gate PER TOKEN -- so it is tested separately from `block`'s own carry test.
///
/// EVERY WIDTH COMES FROM A TENSOR: the f-gate's hidden width is `f_a.len() / d` and the output
/// projection's input width is the channel count, never a GLM constant. The prefill could not
/// serve Kimi for twenty rounds because widths were hard-coded somewhere like this.
#[allow(clippy::too_many_arguments)]
pub fn kda_n(
    w: &KdaWeights,
    xs: &[Vec<f64>],
    heads: usize,
    head_dim: usize,
    d: usize,
    eps: f64,
    gate_lower_bound: Option<f64>,
    state: &mut KdaState,
    dispatch: Option<&dyn crate::dispatch::KernelDispatcher>,
) -> Vec<Vec<f64>> {
    let n = xs.len();
    let channels = heads * head_dim;
    assert_eq!(w.attn_norm.len(), d, "kda_norm is {} not d {d}", w.attn_norm.len());
    assert_eq!(w.a_log.len(), heads, "a_log is {} not heads {heads}", w.a_log.len());
    assert_eq!(w.o_norm.len(), head_dim, "kda_o_norm is {} not head_dim {head_dim}", w.o_norm.len());
    assert_eq!(w.beta.len(), d * heads, "kda_beta is {} not d x heads", w.beta.len());
    assert_eq!(w.dt_bias.len(), channels, "kda_dt_bias is {} not channels {channels}", w.dt_bias.len());
    assert_eq!(w.f_a.len() % d, 0, "f_a is {} which is not a multiple of d {d}", w.f_a.len());
    let f_hidden = w.f_a.len() / d;
    assert_eq!(w.f_b.len(), channels * f_hidden, "f_b is {} not channels x {f_hidden}", w.f_b.len());

    let params = BlockParams {
        heads,
        head_dim,
        a_log: w.a_log.iter().map(|v| *v as f64).collect(),
        conv_q: kda_conv_taps(w.q_conv, channels),
        conv_k: kda_conv_taps(w.k_conv, channels),
        conv_v: kda_conv_taps(w.v_conv, channels),
        dt_bias: w.dt_bias.iter().map(|v| *v as f64).collect(),
        eps,
        gate_lower_bound,
    };

    // One matvec, w[r * k + c] . x, the layout every plane above declares.
    //
    // ROUND 508: two accumulations of the SAME product, selected by `DS4_KDA_F32_MV`.
    //
    // Why this is the hot spot. Round 507 timed all 34 KDA blocks at 138.4 ms within 1.08x on
    // identical shapes -- 137,736,384 weight values each, of which 134.2M (97.5%) pass through
    // this closure: q, k, v, f_a, f_b, the output gate and `output`. That is 1.00 GMAC/s, against
    // 5.4 GMAC/s measured on this host for the NEON f32 Q2_K dot (round 501), and the bucket is
    // neither bandwidth-bound (3.97 GB/s, one to two per cent of this host's) nor cache-bound
    // (flat across 31 tokens while the MoE fell 11x).
    //
    // Why the f64 arm is slow: `m[...] as f64` widens EVERY weight inside the innermost loop.
    // The weights are already `&[f32]`, so the widening buys nothing, and a per-element f32->f64
    // conversion in the inner loop means a 128-bit vector register holds two lanes instead of
    // four and the conversion itself sits on the critical path.
    //
    // Why the f64 arm is KEPT rather than replaced: f32 accumulation over k = 4096 is not the
    // same number as f64 accumulation, and this path runs through 34 blocks before a 154,880-way
    // argmax. The f64 arm is the reference the f32 arm is diffed against; the 32-token sequence
    // has been identical across rounds 505, 506 and 507 and is the oracle. Do not delete the f64
    // arm until a round records that the sequences agree.
    //
    // The recurrence in `block()` stays f64 either way: this changes matvec accumulation only,
    // so whatever time remains after the switch names the recurrence's share.
    let f32_mv = kda_f32_mv_on();
    let mv = |m: &[f32], x: &[f64], k: usize, rows: usize| -> Vec<f64> {
        // K3's KDA q/k/v/g are 8192 x 7168 and have verified w8a8 device kernels; everything
        // else stays on the CPU arms below.
        if std::env::var_os("DS4_TRACE_KDA").is_some() {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!("[kda-mv] k={k} rows={rows} dispatch={}", dispatch.is_some());
            }
        }
        if let Some(dsp) = dispatch {
            // The checkpoint's own KDA shapes: (7168 -> 12288) for q/k/v/g and (12288 -> 7168) for o.
            // The 8192 variant is the corpus kernel's shape, kept for the older check. Only a
            // dispatcher that OWNS the device kernels may take the call: the CPU dispatcher would
            // compute in f32 and change the tokens the reference tests pin.
            if dsp.handles_kda_w8a8()
                && ((k == 7168 && (rows == 8192 || rows == 12288)) || (k == 12288 && rows == 7168))
            {
                let xf: Vec<f32> = x.iter().map(|v| *v as f32).collect();
                if let Some(y) = dsp.matvec_kda_w8a8(m, &xf, rows) {
                    return y.into_iter().map(|v| v as f64).collect();
                }
            }
        }
        if f32_mv {
            // One conversion of the activation per call (d or channels values) against k * rows
            // products, so the conversion is well under a per cent of the work it enables.
            let xf: Vec<f32> = x.iter().map(|v| *v as f32).collect();
            (0..rows)
                .map(|r| {
                    // ROUND 513: eight partial sums instead of one serial accumulator.
                    dot8(&m[r * k..r * k + k], &xf) as f64
                })
                .collect()
        } else {
            (0..rows).map(|r| (0..k).map(|c| m[r * k + c] as f64 * x[c]).sum()).collect()
        }
    };
    let sigmoid_all = |v: Vec<f64>| -> Vec<f64> { v.into_iter().map(sigmoid).collect() };
    // DS4_KDA_SUBPROF: which of the KDA projections owns the attention time. The campaign's
    // GLM measurements attributed 97.5% of a KDA block to these matvecs; K3's block is 4.8 s
    // against GLM's 0.14 s, so the split has to be measured, not assumed.
    let subprof = std::env::var_os("DS4_KDA_SUBPROF").is_some();
    macro_rules! tmv {
        ($label:expr, $m:expr, $x:expr, $k:expr, $rows:expr) => {{
            let __t = std::time::Instant::now();
            let __v = mv($m, $x, $k, $rows);
            if subprof {
                eprintln!("[kda-sub] {} {:.1}ms", $label, __t.elapsed().as_secs_f64() * 1e3);
            }
            __v
        }};
    }
    let ones_d = vec![1.0f64; d];
    let nw: Vec<f64> = w.attn_norm.iter().map(|t| *t as f64).collect();
    let kda_tap_layer = if std::env::var_os("DS4_KDA_TAPS").is_some() {
        KDA_TAP_LAYER.load(std::sync::atomic::Ordering::Relaxed)
    } else {
        usize::MAX
    };

    // ONE TRANSFER PER LAYER: pack the four 12288 x 7168 planes and publish them together, so the
    // per-plane launches below hit the device instead of each paying its own 88 MB H2D.
    if let Some(dsp) = dispatch {
        if dsp.handles_kda_w8a8() {
            let mut planes: Vec<(&[f32], usize, usize)> =
                vec![(w.q, d, channels), (w.k, d, channels), (w.v, d, channels)];
            if let KdaOutGate::Direct(wg) = &w.out_gate {
                planes.push((wg, d, channels));
            }
            // The output projection is the fifth plane of the same layer (7168 x 12288).
            planes.push((w.output, channels, d));
            dsp.kda_prefetch(&planes);
        }
    }
    let (mut q, mut k, mut v, mut gate, mut ogate, mut beta) =
        (Vec::with_capacity(n * channels), Vec::with_capacity(n * channels),
         Vec::with_capacity(n * channels), Vec::with_capacity(n * channels),
         Vec::with_capacity(n * channels), Vec::with_capacity(n * heads));
    for x in xs.iter() {
        assert_eq!(x.len(), d, "a token is {} wide not d {d}", x.len());
        let xin = gated_rms_norm(x, &nw, &ones_d, eps);
        let q_t = tmv!("q", w.q, &xin, d, channels);
        let k_t = tmv!("k", w.k, &xin, d, channels);
        let v_t = tmv!("v", w.v, &xin, d, channels);
        if kda_tap_layer != usize::MAX {
            let s = |v: &[f64]| v.iter().sum::<f64>();
            eprintln!("[kdatap] {kda_tap_layer} xin {:.6}", s(&xin));
            eprintln!("[kdatap] {kda_tap_layer} q {:.6}", s(&q_t));
            eprintln!("[kdatap] {kda_tap_layer} k {:.6}", s(&k_t));
            eprintln!("[kdatap] {kda_tap_layer} v {:.6}", s(&v_t));
        }
        q.extend(q_t);
        k.extend(k_t);
        v.extend(v_t);
        // dt = f_b(f_a(xin)). The dt_bias and the choice of decay form belong to the recurrence.
        let hid = tmv!("f_a", w.f_a, &xin, d, f_hidden);
        let gate_t = tmv!("f_b", w.f_b, &hid, f_hidden, channels);
        if kda_tap_layer != usize::MAX {
            eprintln!("[kdatap] {kda_tap_layer} gate {:.6}", gate_t.iter().sum::<f64>());
        }
        gate.extend(gate_t);
        // Beta is per HEAD, and its plane is indexed [head][channel of d] -- not transposed.
        let beta_t = sigmoid_all((0..heads)
            .map(|h| (0..d).map(|c| w.beta[h * d + c] as f64 * xin[c]).sum())
            .collect());
        if kda_tap_layer != usize::MAX {
            eprintln!("[kdatap] {kda_tap_layer} beta {:.6}", beta_t.iter().sum::<f64>());
        }
        beta.extend(beta_t);
        let ogate_raw = match &w.out_gate {
            KdaOutGate::Direct(wg) => tmv!("g", wg, &xin, d, channels),
            KdaOutGate::LowRank { a, b } => {
                let g_hidden = a.len() / d;
                let h = tmv!("g_a", a, &xin, d, g_hidden);
                tmv!("g_b", b, &h, g_hidden, channels)
            }
        };
        if kda_tap_layer != usize::MAX {
            eprintln!("[kdatap] {kda_tap_layer} g2 {:.6}", ogate_raw.iter().sum::<f64>());
        }
        ogate.extend(sigmoid_all(ogate_raw));
    }

    let o_norm: Vec<f64> = w.o_norm.iter().map(|t| *t as f64).collect();
    let t_rec = std::time::Instant::now();
    let out = block(&params, &q, &k, &v, &gate, n, &o_norm, &ogate, &beta, state);
    if std::env::var_os("DS4_KDA_SUBPROF").is_some() {
        eprintln!("[kda-rec] {:.1}ms", t_rec.elapsed().as_secs_f64() * 1e3);
    }
    assert_eq!(w.output.len(), d * channels, "kda_output is {} not d x channels", w.output.len());
    (0..n)
        .map(|t| tmv!("o", w.output, &out[t * channels..(t + 1) * channels], channels, d))
        .collect()
}


/// The layer whose KDA internals a tap run should print, set by the decode caller.
/// `usize::MAX` means "no taps"; tests and examples leave it there.
pub static KDA_TAP_LAYER: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

#[cfg(test)]
mod kda_lift_tests {
    use super::*;

    /// A deterministic synthetic block, with every width DIFFERENT so a transposed read or a
    /// swapped width cannot stay in bounds by luck: d = 6, heads = 2, head_dim = 4 (channels = 8),
    /// f-gate hidden = 3.
    struct Fix {
        norm: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>,
        qc: Vec<f32>, kc: Vec<f32>, vc: Vec<f32>,
        a_log: Vec<f32>, dt: Vec<f32>, beta: Vec<f32>,
        fa: Vec<f32>, fb: Vec<f32>, onorm: Vec<f32>,
        ga: Vec<f32>, gb: Vec<f32>, out: Vec<f32>,
    }

    const D: usize = 6;
    const HEADS: usize = 2;
    const HD: usize = 4;
    const CH: usize = HEADS * HD;
    const FH: usize = 3;

    fn fixture() -> Fix {
        let f = |n: usize, s: f32, o: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32) * s + o).sin() * 0.7).collect()
        };
        Fix {
            norm: f(D, 0.31, 0.2).iter().map(|v| 1.0 + v * 0.3).collect(),
            q: f(CH * D, 0.11, 0.0), k: f(CH * D, 0.13, 0.4), v: f(CH * D, 0.17, 0.9),
            qc: f(4 * CH, 0.23, 0.1), kc: f(4 * CH, 0.29, 0.5), vc: f(4 * CH, 0.37, 0.7),
            // a_log is already -exp(A_log) in the file, so it must be NEGATIVE here.
            a_log: (0..HEADS).map(|h| -0.3 - 0.2 * h as f32).collect(),
            dt: f(CH, 0.41, 0.3).iter().map(|v| v - 0.5).collect(),
            beta: f(D * HEADS, 0.43, 0.2),
            fa: f(FH * D, 0.47, 0.6), fb: f(CH * FH, 0.53, 0.1),
            onorm: f(HD, 0.59, 0.8).iter().map(|v| 1.0 + v * 0.2).collect(),
            ga: f(FH * D, 0.61, 0.3), gb: f(CH * FH, 0.67, 0.9),
            out: f(D * CH, 0.71, 0.2),
        }
    }

    fn weights(x: &Fix) -> KdaWeights<'_> {
        KdaWeights {
            attn_norm: &x.norm, q: &x.q, k: &x.k, v: &x.v,
            q_conv: &x.qc, k_conv: &x.kc, v_conv: &x.vc,
            a_log: &x.a_log, dt_bias: &x.dt, beta: &x.beta,
            f_a: &x.fa, f_b: &x.fb, o_norm: &x.onorm,
            out_gate: KdaOutGate::LowRank { a: &x.ga, b: &x.gb },
            output: &x.out,
        }
    }

    fn tokens(n: usize) -> Vec<Vec<f64>> {
        (0..n)
            .map(|t| (0..D).map(|i| (((t * D + i) as f64) * 0.19).sin() * 1.6).collect())
            .collect()
    }

    /// THE PROPERTY A DECODE STEP MUST HAVE, through the WHOLE assembly.
    ///
    /// `block`'s own carry is already tested, but it receives projections and a beta that someone
    /// else computed. `kda_n` recomputes the input norm, four projections, the f-gate, beta and
    /// the output gate per token, so the equivalence has to be re-established here: a decode step
    /// that derived any of those from the wrong position, or rebuilt the conv history, would pass
    /// the sibling test and fail this one.
    #[test]
    fn the_whole_assembly_in_one_call_equals_one_token_at_a_time() {
        let fx = fixture();
        let w = weights(&fx);
        let xs = tokens(5);
        let eps = 1e-5;
        let glb = Some(-5.0);

        let mut st_whole = KdaState::new(HEADS, HD);
        let whole = kda_n(&w, &xs, HEADS, HD, D, eps, glb, &mut st_whole, None);
        assert_eq!(whole.len(), 5);
        assert!(whole.iter().flatten().all(|v| v.is_finite()), "the block produced a non-finite value");
        let mag = whole.iter().flatten().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(mag > 1e-6, "vacuous: the whole output is {mag:.3e}");

        let mut st = KdaState::new(HEADS, HD);
        let mut piece = Vec::new();
        for x in xs.iter() {
            let one = kda_n(&w, std::slice::from_ref(x), HEADS, HD, D, eps, glb, &mut st, None);
            piece.push(one.into_iter().next().unwrap());
        }
        let worst = whole.iter().flatten().zip(piece.iter().flatten())
            .map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(
            worst < 1e-12,
            "one {}-token call and {} single-token calls on a carried state must agree, \
             worst |diff| = {worst:.3e}", xs.len(), xs.len()
        );

        // NEGATIVE CONTROL: a FRESH state per token must DISAGREE. Without it the agreement above
        // could hold on a fixture whose history never mattered -- the same control the recurrence's
        // own carry test carries, for the same reason.
        let mut fresh = Vec::new();
        for x in xs.iter() {
            let one = kda_n(&w, std::slice::from_ref(x), HEADS, HD, D, eps, glb,
                            &mut KdaState::new(HEADS, HD), None);
            fresh.push(one.into_iter().next().unwrap());
        }
        let ctl = whole.iter().flatten().zip(fresh.iter().flatten())
            .map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(
            ctl > 1e-6,
            "the fixture is vacuous: dropping the carried state changed the output by only \
             {ctl:.3e}, so the agreement above proves nothing"
        );
    }

    /// The conv taps are REVERSED on load, and that is not detectable from a single output -- so
    /// assert the mapping itself. Round 456 needed an oracle to settle the direction; this keeps
    /// the settled answer from drifting.
    #[test]
    fn the_conv_taps_are_reversed_per_channel_on_load() {
        let raw: Vec<f32> = (0..8).map(|i| i as f32).collect(); // 2 channels, tap-major
        let taps = kda_conv_taps(&raw, 2);
        assert_eq!(taps[0], [3.0, 2.0, 1.0, 0.0], "channel 0 taps must be reversed");
        assert_eq!(taps[1], [7.0, 6.0, 5.0, 4.0], "channel 1 taps must be reversed");
    }

    /// Both output-gate shapes must be accepted, and they must NOT agree with each other on the
    /// same fixture -- otherwise the enum is decorative and a Kimi checkpoint could silently take
    /// the GLM arm.
    #[test]
    fn the_two_output_gate_shapes_are_both_read_and_are_distinguishable() {
        let fx = fixture();
        let xs = tokens(3);
        let direct: Vec<f32> = (0..CH * D).map(|i| ((i as f32) * 0.09).cos() * 0.5).collect();
        let low = kda_n(&weights(&fx), &xs, HEADS, HD, D, 1e-5, Some(-5.0),
                        &mut KdaState::new(HEADS, HD), None);
        let mut w2 = weights(&fx);
        w2.out_gate = KdaOutGate::Direct(&direct);
        let dir = kda_n(&w2, &xs, HEADS, HD, D, 1e-5, Some(-5.0), &mut KdaState::new(HEADS, HD), None);
        let gap = low.iter().flatten().zip(dir.iter().flatten())
            .map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(gap > 1e-6, "the two gate shapes produced the same output ({gap:.3e}), so the enum is not read");
        assert!(dir.iter().flatten().all(|v| v.is_finite()), "the direct gate arm produced a non-finite value");
    }
}

#[cfg(test)]
mod dot8_tests {
    use super::dot8;

    /// ROUND 513: eight partial sums reorder the summation, so the test that matters is that no
    /// TERM is lost, not that the bits match a serial loop. The tolerance is relative against an
    /// f64 reference and is deliberately not bit-equality -- demanding that would pin the very
    /// reordering the function exists to perform.
    #[test]
    fn eight_partial_sums_agree_with_an_f64_reference() {
        for k in [8usize, 64, 4096] {
            let row: Vec<f32> = (0..k).map(|i| (i as f32 * 0.013).sin()).collect();
            let x: Vec<f32> = (0..k).map(|i| (i as f32 * 0.021).cos()).collect();
            let want: f64 = row.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
            let got = dot8(&row, &x) as f64;
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "k={k}: dot8 {got} vs f64 reference {want}"
            );
        }
    }

    /// A row length indivisible by eight must still contribute every term. Round 511 shipped a
    /// version whose remainder handling was never exercised by the decode path, where k is 4096
    /// and divides evenly -- so the tail is exactly the arm a real measurement cannot reach.
    #[test]
    fn a_row_length_indivisible_by_eight_keeps_every_term() {
        for k in [1usize, 3, 7, 9, 15, 17, 4095] {
            let row: Vec<f32> = (0..k).map(|i| 1.0 + i as f32 * 0.5).collect();
            let x = vec![2.0f32; k];
            let want: f64 = row.iter().map(|a| *a as f64 * 2.0).sum();
            let got = dot8(&row, &x) as f64;
            assert!(
                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                "k={k}: dot8 {got} vs reference {want} -- a dropped tail shows up here"
            );
        }
    }

    /// The contract `dot8` relies on: `x` covers the row. A short `x` must PANIC rather than
    /// return a dot product over fewer columns, which is what a `min()` would have done.
    #[test]
    #[should_panic(expected = "range end index")]
    fn an_x_shorter_than_the_row_panics_instead_of_dropping_columns() {
        let row = vec![1.0f32; 16];
        let x = vec![1.0f32; 8];
        let _ = dot8(&row, &x);
    }
}
