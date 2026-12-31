//! Cross-check `kda_block::step` against an INDEPENDENT numpy implementation (see ~/kda/ref.py).
//!
//! The numpy version is written from the formula with an outer-product state update and `S.T @ k` reads; this one
//! uses explicit loops. Agreement to 1e-12 across three shapes is what makes the recurrence's arithmetic a
//! CORRECTNESS check rather than a consistency check -- the only discharge available on a host where llama.cpp
//! refuses GLM 5.3's architecture.
//!
//! usage: kda_crosscheck <case-file>

use engine_core::kda_block::{new_state, step};

fn main() -> anyhow::Result<()> {
    // ROUND 456: THE SSM-CONV ORACLE, and the TAP-ORDER CONVENTION it settles.
    //
    // `ggml_ssm_conv`'s inner loop is `sumf += s[i0 + i1*ncs] * c[i0 + i1*nc]` over a window
    // starting at the output token, and `sx`'s first `d_conv - 1` entries are the HISTORY.
    // So `c[0]` multiplies the OLDEST element of the window and `c[d_conv - 1]` the CURRENT
    // token -- the reverse of this crate's `conv4_causal`, whose `w[j]` multiplies `x[t - j]`.
    //
    // The cases below carry the taps in GGML's order and this check reverses them, so the
    // convention is pinned by numbers. Getting it wrong is silent: both orders produce a
    // plausible convolution.
    if let Some(p) = std::env::var_os("CONV_CASES").map(std::path::PathBuf::from) {
        let text = std::fs::read_to_string(&p)?;
        let mut it = text.lines();
        let mut worst = 0.0f64;
        let mut cases = 0usize;
        while let Some(head) = it.next() {
            let Some(rest) = head.strip_prefix("CONV4 ") else { continue };
            let hv: Vec<&str> = rest.split_whitespace().collect();
            let c_n: usize = hv[0].parse()?;
            let t_n: usize = hv[1].parse()?;
            let mut row = |want: &str| -> anyhow::Result<Vec<f64>> {
                let line = it.next().ok_or_else(|| anyhow::anyhow!("truncated at {want}"))?;
                let mut sp = line.split_whitespace();
                anyhow::ensure!(sp.next().unwrap_or("") == want, "expected {want}");
                Ok(sp.map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect())
            };
            // GGML-order taps per channel, reversed into this crate's newest-first order.
            let mut taps: Vec<[f64; 4]> = Vec::with_capacity(c_n);
            for _ in 0..c_n {
                let g = row("w")?;
                anyhow::ensure!(g.len() == 4, "d_conv must be 4 here");
                taps.push([g[3], g[2], g[1], g[0]]);
            }
            let mut xs: Vec<Vec<f64>> = vec![Vec::with_capacity(t_n); c_n];
            let mut os: Vec<Vec<f64>> = vec![Vec::with_capacity(t_n); c_n];
            for _ in 0..t_n {
                let x = row("x")?;
                let o = row("o")?;
                for c in 0..c_n {
                    xs[c].push(x[c]);
                    os[c].push(o[c]);
                }
            }
            for c in 0..c_n {
                let got = engine_core::kda_block::conv4_causal(&xs[c], &taps[c]);
                let e = got.iter().zip(&os[c]).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                worst = worst.max(e);
                println!("conv4 channel {c}: worst |rust - ggml| = {e:.3e}");
            }
            cases += 1;
        }
        anyhow::ensure!(cases > 0, "no CONV4 cases parsed");
        anyhow::ensure!(worst < 1e-6, "conv4_causal DISAGREES with ggml_ssm_conv by {worst:.3e}");
        println!("PASS: {cases} cases agree with ggml_ssm_conv under REVERSED taps, worst {worst:.3e}");
        return Ok(());
    }

    // ROUND 455: THE L2-NORM ORACLE. `build_gdn_l2_norm` is not a single ggml op but a
    // composition -- `scale(rms_norm(x, eps/n), 1/sqrt(n))` (models.h:14) -- and `l2_norm`
    // here claims that collapses to `x / sqrt(sum(x^2) + eps)`. The claim is an ALGEBRAIC
    // DERIVATION of mine, load-bearing in that function's doc comment, so it is checked by
    // numbers from the real ops rather than left as my arithmetic.
    if let Some(p) = std::env::var_os("L2_CASES").map(std::path::PathBuf::from) {
        let text = std::fs::read_to_string(&p)?;
        let mut it = text.lines();
        let mut worst = 0.0f64;
        let mut cases = 0usize;
        while let Some(head) = it.next() {
            let Some(rest) = head.strip_prefix("L2 ") else { continue };
            let hv: Vec<&str> = rest.split_whitespace().collect();
            let n: usize = hv[0].parse()?;
            let eps: f64 = hv[1].parse()?;
            let mut get = |want: &str| -> anyhow::Result<Vec<f64>> {
                let line = it.next().ok_or_else(|| anyhow::anyhow!("truncated at {want}"))?;
                let mut sp = line.split_whitespace();
                anyhow::ensure!(sp.next().unwrap_or("") == want, "expected {want}");
                Ok(sp.map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect())
            };
            let x = get("x")?;
            let want = get("o")?;
            anyhow::ensure!(x.len() == n, "case width {} != {n}", x.len());
            let got = engine_core::kda_block::l2_norm(&x, eps);
            let e = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            worst = worst.max(e);
            cases += 1;
            println!("l2 n={n}: worst |rust - ggml| = {e:.3e}");
        }
        anyhow::ensure!(cases > 0, "no L2 cases parsed");
        anyhow::ensure!(worst < 1e-6, "l2_norm DISAGREES with build_gdn_l2_norm by {worst:.3e}");
        println!("PASS: {cases} cases agree with scale(rms_norm(x, eps/n), 1/sqrt(n)), worst {worst:.3e}");
        return Ok(());
    }

    // ROUND 454: THE UPSTREAM ORACLE. Cases emitted by a harness that runs llama.cpp's public
    // `ggml_gated_delta_net_ext` on synthetic tensors through the CPU backend -- no model, no
    // checkpoint, no inference run. The gate is passed to the op as the LOG-DECAY per channel,
    // so both sides see the same decay and this isolates the RECURRENCE from the gate's
    // functional form (settled separately in rounds 448-450 by reading).
    //
    // Upstream computes in f32 and this reference in f64, so the tolerance is f32-level. A
    // disagreement far above that is a real divergence; one at 1e-7 is the oracle's own precision.
    // ROUND 467: the MLA oracle. Upstream computes the attention in its ABSORBED form --
    // q_abs = wk_b^T q, then kq = latent . q_abs, softmax, kqv = latent^T . p, and wv_b applied
    // AFTER the attention (src/llama-graph.cpp, build_attn_mha's non-flash branch). This path
    // computes the same thing in the KEY-SIDE form: k_s = wk_b . latent_s, v_s = wv_b . latent_s,
    // then a causal softmax. The two are equal by associativity and linearity -- a claim this
    // campaign has ASSERTED since round 461 and never measured. That is what this compares.
    if let Some(path6) = std::env::var_os("MLA_CASES").map(std::path::PathBuf::from) {
        let t6 = std::fs::read_to_string(&path6)?;
        let mut it = t6.lines();
        let mut worst6 = 0.0f64;
        let mut cases = 0usize;
        while let Some(head) = it.next() {
            let Some(rest) = head.strip_prefix("MLA ") else { continue };
            let hv: Vec<&str> = rest.split_whitespace().collect();
            let hd: usize = hv[0].parse()?;
            let lat: usize = hv[1].parse()?;
            let heads: usize = hv[2].parse()?;
            let n: usize = hv[3].parse()?;
            let mut row = |want: &str| -> anyhow::Result<Vec<f64>> {
                let line = it.next().ok_or_else(|| anyhow::anyhow!("truncated at {want}"))?;
                let mut sp = line.split_whitespace();
                let name = sp.next().unwrap_or("");
                anyhow::ensure!(name == want, "expected {want}, got {name}");
                Ok(sp.map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect())
            };
            // the oracle prints wk_b as LAT rows of HD*heads, and wv_b as HD rows of LAT*heads,
            // each in the FILE's own order for that tensor -- which is why they differ.
            let mut wkb = vec![0.0f32; hd * lat * heads];
            for j in 0..lat {
                let r = row("wkb")?;
                anyhow::ensure!(r.len() == hd * heads, "wkb row is {} not {}", r.len(), hd * heads);
                for (idx, val) in r.iter().enumerate() {
                    let (h, i) = (idx / hd, idx % hd);
                    wkb[h * hd * lat + j * hd + i] = *val as f32;
                }
            }
            let mut wvb = vec![0.0f32; lat * hd * heads];
            for r_i in 0..hd {
                let r = row("wvb")?;
                anyhow::ensure!(r.len() == lat * heads, "wvb row is {} not {}", r.len(), lat * heads);
                for (idx, val) in r.iter().enumerate() {
                    let (h, c) = (idx / lat, idx % lat);
                    wvb[h * lat * hd + r_i * lat + c] = *val as f32;
                }
            }
            let (mut qs, mut ks, mut vs, mut want) = (vec![], vec![], vec![], vec![]);
            for _ in 0..n {
                qs.push(row("q")?);
                let latent = row("lat")?;
                ks.push(engine_core::mla_block::absorb_k(&wkb, &latent, heads, lat));
                vs.push(engine_core::mla_block::absorb_v(&wvb, &latent, heads, lat));
                want.push(row("o")?);
            }
            let got = engine_core::mla_block::mla_attend(&qs, &ks, &vs, heads, hd);
            anyhow::ensure!(got.len() == want.len(), "mla_attend gave {} rows not {}", got.len(), want.len());
            for (t, (g, w)) in got.iter().zip(&want).enumerate() {
                anyhow::ensure!(g.len() == w.len(), "row {t} is {} not {}", g.len(), w.len());
                let e = g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                worst6 = worst6.max(e);
                println!("mla t={t}: worst |rust - ggml| = {e:.3e}");
            }
            cases += 1;
        }
        anyhow::ensure!(cases > 0, "no MLA cases parsed from {path6:?}");
        anyhow::ensure!(
            worst6 < 1e-5,
            "the key-side MLA DISAGREES with upstream's absorbed form by {worst6:.3e} over \
             {cases} case(s). The two are supposed to be equal by associativity; see round 467.");
        println!("PASS: {cases} MLA case(s) agree with upstream's absorbed form, worst {worst6:.3e}");
        return Ok(());
    }

    // ROUND 476: the FULL-CHAIN MLA oracle, whose inputs are the HIDDEN STATE and the WEIGHTS.
    //
    // Round 467's MLA oracle (above) takes q and latent as GIVEN INPUTS, so it begins downstream
    // of every RMS norm and every projection in the block. Round 475 measured what that blind spot
    // costs: mla_n and mla_1token never applied attn_kv_a_norm at all -- they read the tensor for
    // its LENGTH and discarded its values -- and on GLM-5.3-Flash-Q2 the first MLA block's output
    // was wrong by 10.6x and the model emitted a different token, with no oracle able to see it.
    // Here the compared region runs from x to y, so the three norms and the four projections are
    // all inside it. mla_chain_oracle.cpp composes the same chain from ggml's public ops.
    if let Some(path7) = std::env::var_os("MLA2_CASES").map(std::path::PathBuf::from) {
        let t7 = std::fs::read_to_string(&path7)?;
        let mut it = t7.lines();
        let mut worst7 = 0.0f64;
        let mut cases = 0usize;
        while let Some(head) = it.next() {
            let Some(rest) = head.strip_prefix("MLA2 ") else { continue };
            let hv: Vec<&str> = rest.split_whitespace().collect();
            anyhow::ensure!(hv.len() >= 7, "MLA2 header has {} fields not 7", hv.len());
            let d: usize = hv[0].parse()?;
            let q_lora: usize = hv[1].parse()?;
            let lat: usize = hv[2].parse()?;
            let heads: usize = hv[3].parse()?;
            let hd: usize = hv[4].parse()?;
            let n: usize = hv[5].parse()?;
            let eps: f64 = hv[6].parse()?;
            let mut row = |want: &str| -> anyhow::Result<Vec<f64>> {
                let line = it.next().ok_or_else(|| anyhow::anyhow!("truncated at {want}"))?;
                let mut sp = line.split_whitespace();
                let name = sp.next().unwrap_or("");
                anyhow::ensure!(name == want, "expected {want}, got {name}");
                Ok(sp.map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect())
            };
            // Every matrix but wk_b / wv_b is emitted in the reference's own flat order, which is
            // also ggml's: mv(m, x, k, rows) reads m[r*k + c] and ggml reads data[i1*ne0 + i0]
            // with ne0 = k. So these need no shuffling, only a width check.
            let take = |v: Vec<f64>, want: usize, what: &str| -> anyhow::Result<Vec<f32>> {
                anyhow::ensure!(v.len() == want, "{what} is {} not {want}", v.len());
                Ok(v.iter().map(|x| *x as f32).collect())
            };
            let w_an   = take(row("an")?,   d,               "attn_norm")?;
            let w_qa   = take(row("qa")?,   q_lora * d,      "q_a")?;
            let w_qan  = take(row("qan")?,  q_lora,          "q_a_norm")?;
            let w_qb   = take(row("qb")?,   heads * hd * q_lora, "q_b")?;
            let w_kva  = take(row("kva")?,  lat * d,         "kv_a_mqa")?;
            let w_kvan = take(row("kvan")?, lat,             "kv_a_norm")?;
            let w_o    = take(row("wo")?,   d * heads * hd,  "output")?;
            // wk_b and wv_b arrive in mla_oracle's emission shape -- LAT rows of HD*heads and HD
            // rows of LAT*heads, each in the FILE's own order for that tensor, which is why the two
            // reconstructions differ (round 466).
            let mut wkb = vec![0.0f32; hd * lat * heads];
            for j in 0..lat {
                let r = row("wkb")?;
                anyhow::ensure!(r.len() == hd * heads, "wkb row is {} not {}", r.len(), hd * heads);
                for (idx, val) in r.iter().enumerate() {
                    let (h, i) = (idx / hd, idx % hd);
                    wkb[h * hd * lat + j * hd + i] = *val as f32;
                }
            }
            let mut wvb = vec![0.0f32; lat * hd * heads];
            for r_i in 0..hd {
                let r = row("wvb")?;
                anyhow::ensure!(r.len() == lat * heads, "wvb row is {} not {}", r.len(), lat * heads);
                for (idx, val) in r.iter().enumerate() {
                    let (h, c) = (idx / lat, idx % lat);
                    wvb[h * lat * hd + r_i * lat + c] = *val as f32;
                }
            }
            let (mut xs, mut want) = (vec![], vec![]);
            for _ in 0..n {
                xs.push(row("x")?);
                want.push(row("y")?);
            }
            let w = engine_core::mla_block::MlaWeights {
                attn_norm: &w_an, q_a: &w_qa, q_a_norm: &w_qan, q_b: &w_qb,
                kv_a_mqa: &w_kva, kv_a_norm: &w_kvan, k_b: &wkb, v_b: &wvb, output: &w_o,
            };
            let got = engine_core::mla_block::mla_n(&w, &xs, heads, lat, d, eps);
            anyhow::ensure!(got.len() == want.len(), "mla_n gave {} rows not {}", got.len(), want.len());
            for (t, (g, wv)) in got.iter().zip(&want).enumerate() {
                anyhow::ensure!(g.len() == wv.len(), "row {t} is {} not {}", g.len(), wv.len());
                // Relative to the row's own magnitude: the chain ends in a projection whose outputs
                // scale with d, so an absolute bound would be a different test at every width.
                let mag = wv.iter().map(|b| b.abs()).fold(1e-12f64, f64::max);
                let e = g.iter().zip(wv).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max) / mag;
                worst7 = worst7.max(e);
                println!("mla2 t={t}: worst |rust - ggml| / |ggml| = {e:.3e}");
            }
            cases += 1;
        }
        anyhow::ensure!(cases > 0, "no MLA2 cases parsed from {path7:?}");
        anyhow::ensure!(
            worst7 < 1e-5,
            "the full MLA chain DISAGREES with upstream's composition by {worst7:.3e} (relative) \
             over {cases} case(s). Unlike round 467's oracle this one spans x to y, so a missing \
             or misplaced RMS norm, a wrong projection layout and a head-slicing error are all \
             inside the compared region; see round 476.");
        println!("PASS: {cases} full-chain MLA case(s) agree with upstream, worst {worst7:.3e} relative");
        return Ok(());
    }

    // ROUND 465: the WHOLE-BLOCK oracle. Rounds 454-456 checked three ops in ISOLATION, which
    // cannot see a composition error by construction -- and five of the ten divergences closed so
    // far were in the ORDER or PLACEMENT of pieces, not in a piece. Round 463 established that the
    // token comparison is unavailable (the local llama.cpp build cannot load this checkpoint), so
    // this is the end-to-end check that replaces it: the entire chain, composed from ggml's public
    // ops in the order read off build_kda_layer, against kda_block::block on the same inputs.
    if let Some(path5) = std::env::var_os("BLOCK_CASES").map(std::path::PathBuf::from) {
        let t5 = std::fs::read_to_string(&path5)?;
        let mut it = t5.lines();
        let mut worst5 = 0.0f64;
        let mut cases = 0usize;
        while let Some(head) = it.next() {
            let Some(rest) = head.strip_prefix("BLOCK ") else { continue };
            let hv: Vec<&str> = rest.split_whitespace().collect();
            let d: usize = hv[0].parse()?;
            let heads: usize = hv[1].parse()?;
            let tokens: usize = hv[2].parse()?;
            let bound: f64 = hv[3].parse()?;
            let channels = heads * d;
            let mut row = |want: &str| -> anyhow::Result<Vec<f64>> {
                let line = it.next().ok_or_else(|| anyhow::anyhow!("truncated at {want}"))?;
                let mut sp = line.split_whitespace();
                let name = sp.next().unwrap_or("");
                anyhow::ensure!(name == want, "expected {want}, got {name}");
                Ok(sp.map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect())
            };
            let a_log = row("alog")?;
            let dt_bias = row("dtbias")?;
            let o_norm_w = row("onw")?;
            let mut taps = |want: &str| -> anyhow::Result<Vec<[f64; 4]>> {
                let mut v = Vec::with_capacity(channels);
                for _ in 0..channels {
                    let r = row(want)?;
                    anyhow::ensure!(r.len() == 4, "{want} has {} taps not 4", r.len());
                    v.push([r[0], r[1], r[2], r[3]]);
                }
                Ok(v)
            };
            let conv_q = taps("convq")?;
            let conv_k = taps("convk")?;
            let conv_v = taps("convv")?;
            // ROUND 465: the carried conv history, round 453's fix. With a ZERO history both
            // sides agree trivially (zero padding and an empty carry are the same numbers), so
            // the oracle feeds a nonzero one -- the only way this fix gets measured at all.
            let mut hist = |want: &str| -> anyhow::Result<Vec<[f64; 3]>> {
                let mut v = Vec::with_capacity(channels);
                for _ in 0..channels {
                    let r = row(want)?;
                    anyhow::ensure!(r.len() == 3, "{want} has {} entries not 3", r.len());
                    v.push([r[0], r[1], r[2]]);
                }
                Ok(v)
            };
            let hist_q = hist("histq")?;
            let hist_k = hist("histk")?;
            let hist_v = hist("histv")?;
            let (mut q, mut k, mut v, mut f, mut beta, mut ogate, mut want) =
                (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            for _ in 0..tokens {
                q.extend(row("q")?);
                k.extend(row("k")?);
                v.extend(row("v")?);
                f.extend(row("f")?);
                beta.extend(row("beta")?);
                ogate.extend(row("ogate")?);
                want.extend(row("o")?);
            }
            let params = engine_core::kda_block::BlockParams {
                heads,
                head_dim: d,
                a_log,
                conv_q,
                conv_k,
                conv_v,
                dt_bias,
                eps: 1e-5,                       // attention.layer_norm_rms_epsilon
                gate_lower_bound: Some(bound),   // the oracle used upstream's bound branch
            };
            let mut st = engine_core::kda_block::KdaState::new(heads, d);
            st.conv_q = hist_q;
            st.conv_k = hist_k;
            st.conv_v = hist_v;
            let got = engine_core::kda_block::block(
                &params, &q, &k, &v, &f, tokens, &o_norm_w, &ogate, &beta, &mut st);
            anyhow::ensure!(got.len() == want.len(), "block returned {} not {}", got.len(), want.len());
            let e = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            worst5 = worst5.max(e);
            cases += 1;
            println!("block d={d} heads={heads} tokens={tokens}: worst |rust - ggml| = {e:.3e}");
        }
        anyhow::ensure!(cases > 0, "no BLOCK cases parsed from {path5:?}");
        anyhow::ensure!(
            worst5 < 1e-5,
            "the WHOLE BLOCK disagrees with the same chain composed from llama.cpp's own ops by \
             {worst5:.3e} over {cases} case(s). The per-op oracles agree, so the error is in the \
             composition -- see round 465's predictions.");
        println!("PASS: {cases} whole-block case(s) agree with the ggml-composed chain, worst {worst5:.3e}");
        return Ok(());
    }

    if let Some(path4) = std::env::var_os("GDN_CASES").map(std::path::PathBuf::from) {
        let t4 = std::fs::read_to_string(&path4)?;
        let mut it = t4.lines();
        let mut worst4 = 0.0f64;
        let mut steps = 0usize;
        while let Some(head) = it.next() {
            let Some(rest) = head.strip_prefix("GDN ") else { continue };
            let hv: Vec<&str> = rest.split_whitespace().collect();
            let d: usize = hv[0].parse()?;
            let tokens: usize = hv[1].parse()?;
            let a_log: f64 = hv[2].parse()?;
            let mut s = engine_core::kda_block::new_state(d);
            for t in 0..tokens {
                let mut get = |want: &str| -> anyhow::Result<Vec<f64>> {
                    let line = it.next().ok_or_else(|| anyhow::anyhow!("truncated at {want}"))?;
                    let mut sp = line.split_whitespace();
                    let name = sp.next().unwrap_or("");
                    anyhow::ensure!(name == want, "expected {want}, got {name}");
                    Ok(sp.map(|x| x.parse::<f64>().unwrap_or(f64::NAN)).collect())
                };
                let q = get("q")?;
                let k = get("k")?;
                let v = get("v")?;
                let dt = get("dt")?;
                let beta = get("beta")?[0];
                let want = get("o")?;
                // `None`: the softplus decay form, which is what the harness inverted to produce g.
                let got = step(&mut s, &q, &k, &v, a_log, &dt, beta, None);
                let e = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                worst4 = worst4.max(e);
                steps += 1;
                println!("gdn t={t}: worst |rust - ggml| = {e:.3e}");
            }
        }
        anyhow::ensure!(steps > 0, "no GDN cases parsed from {path4:?}");
        anyhow::ensure!(
            worst4 < 1e-5,
            "the recurrence DISAGREES with llama.cpp's own op by {worst4:.3e} over {steps} steps"
        );
        println!("PASS: {steps} steps agree with llama.cpp's ggml_gated_delta_net_ext, worst {worst4:.3e}");
        return Ok(());
    }

    let path = std::env::args().nth(1).unwrap_or_else(|| "/tmp/kda_case.txt".into());
    let text = std::fs::read_to_string(&path)?;
    let mut lines = text.lines();
    let mut cases = 0usize;
    let mut worst = 0.0f64;
    while let Some(head) = lines.next() {
        if !head.starts_with("CASE ") {
            continue;
        }
        let h: Vec<&str> = head.split_whitespace().collect();
        let d: usize = h[1].parse()?;
        let a_log: f64 = h[2].parse()?;
        let beta: f64 = h[3].parse()?;
        let mut get = |want: &str| -> anyhow::Result<Vec<f64>> {
            let line = lines.next().ok_or_else(|| anyhow::anyhow!("truncated at {want}"))?;
            let mut it = line.split_whitespace();
            let name = it.next().unwrap_or("");
            anyhow::ensure!(name == want, "expected {want}, got {name}");
            Ok(it.map(|v| v.parse::<f64>().unwrap_or(f64::NAN)).collect())
        };
        let q = get("q")?;
        let k = get("k")?;
        let v = get("v")?;
        let dt = get("dt")?;
        let _g = get("g")?;
        let want = get("o")?;
        anyhow::ensure!(q.len() == d && want.len() == d, "case {cases}: expected width {d}");
        let mut s = new_state(d);
        // ROUND 450: None selects the softplus decay form. This cross-check is synthetic -- it
        // carries no checkpoint and so no gate lower bound; a run against GLM-5.3-Flash must
        // pass Some(-5.0), which is what that checkpoint specifies.
        let got = step(&mut s, &q, &k, &v, a_log, &dt, beta, None);
        let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        worst = worst.max(err);
        cases += 1;
        println!("case {cases} (d={d}): worst |rust - numpy| = {err:.3e}");
        anyhow::ensure!(err < 1e-12, "case {cases} disagrees by {err:.3e} -- one implementation is wrong");
    }
    anyhow::ensure!(cases > 0, "no cases parsed from {path}");
    println!("PASS: {cases} cases agree with the independent numpy recurrence, worst {worst:.3e}");

    // THE OTHER PIECES, same treatment: a conv, a low-rank gate and a gated RMS norm, each against numpy.
    if let Some(path2) = std::env::args().nth(2) {
        let t2 = std::fs::read_to_string(&path2)?;
        let mut it = t2.lines();
        let mut worst2 = 0.0f64;
        while let Some(line) = it.next() {
            let nums = |line: &str| -> Vec<f64> {
                line.split_whitespace().skip(1).filter_map(|v| v.parse::<f64>().ok()).collect()
            };
            if let Some(rest) = line.strip_prefix("CONV ") {
                let wv: Vec<f64> = rest.split_whitespace().filter_map(|v| v.parse().ok()).collect();
                let w: [f64; 4] = [wv[0], wv[1], wv[2], wv[3]];
                let x = nums(it.next().unwrap());
                let want = nums(it.next().unwrap());
                let got = engine_core::kda_block::conv4_causal(&x, &w);
                let e = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                worst2 = worst2.max(e);
                println!("conv:   worst = {e:.3e}");
                anyhow::ensure!(e < 1e-12, "conv disagrees by {e:.3e}");
            } else if line == "GATE" {
                let x = nums(it.next().unwrap());
                let aflat = nums(it.next().unwrap());
                let bflat = nums(it.next().unwrap());
                let bias = nums(it.next().unwrap());
                let want = nums(it.next().unwrap());
                let rows = 3;
                let a: Vec<Vec<f64>> = (0..rows).map(|r| aflat[r * x.len()..(r + 1) * x.len()].to_vec()).collect();
                let b: Vec<Vec<f64>> = (0..bias.len()).map(|r| bflat[r * rows..(r + 1) * rows].to_vec()).collect();
                let got = engine_core::kda_block::low_rank_gate(&x, &a, &b, &bias);
                let e = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                worst2 = worst2.max(e);
                println!("gate:   worst = {e:.3e}");
                anyhow::ensure!(e < 1e-12, "gate disagrees by {e:.3e}");
            } else if let Some(rest) = line.strip_prefix("RMS ") {
                let eps: f64 = rest.trim().parse()?;
                let x = nums(it.next().unwrap());
                let w = nums(it.next().unwrap());
                let g = nums(it.next().unwrap());
                let want = nums(it.next().unwrap());
                let got = engine_core::kda_block::gated_rms_norm(&x, &w, &g, eps);
                let e = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                worst2 = worst2.max(e);
                println!("rmsnorm:worst = {e:.3e}");
                anyhow::ensure!(e < 1e-12, "rmsnorm disagrees by {e:.3e}");
            }
        }
        println!("PASS: conv, gate and rmsnorm agree with numpy, worst {worst2:.3e}");
    }

    // THE ROUTER, against numpy, with a deliberate TIE in every case so both implementations must break it the
    // same way -- the rule that decides which expert a tied score selects.
    if let Some(path3) = std::env::args().nth(3) {
        let t3 = std::fs::read_to_string(&path3)?;
        let mut it = t3.lines();
        let mut worst3 = 0.0f64;
        let mut n = 0usize;
        while let Some(head) = it.next() {
            let Some(rest) = head.strip_prefix("ROUTE ") else { continue };
            let v: Vec<usize> = rest.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            let (d, n_exp, k) = (v[0], v[1], v[2]);
            let mut get = |want: &str| -> Vec<f64> {
                let line = it.next().unwrap_or("");
                let mut sp = line.split_whitespace();
                debug_assert_eq!(sp.next().unwrap_or(""), want);
                sp.filter_map(|x| x.parse().ok()).collect()
            };
            let x = get("x");
            let router_f = get("router");
            let bias_f = get("bias");
            let want_w = get("w");
            let want_i: Vec<usize> = get("idx").iter().map(|v| *v as usize).collect();
            let router: Vec<f32> = router_f.iter().map(|v| *v as f32).collect();
            let bias: Vec<f32> = bias_f.iter().map(|v| *v as f32).collect();
            let scored = engine_core::moe_route::scores(&router, &bias, &x, d, n_exp);
            let got = engine_core::moe_route::top_k_weights(&scored, k)?;
            anyhow::ensure!(got.len() == want_i.len(), "route selected {} of {}", got.len(), want_i.len());
            for (i, (gw, gi)) in got.iter().enumerate() {
                anyhow::ensure!(
                    *gi == want_i[i],
                    "case {n}: position {i} chose expert {gi}, numpy chose {} -- the TIE rule differs",
                    want_i[i]
                );
                worst3 = worst3.max((gw - want_w[i]).abs());
            }
            n += 1;
        }
        anyhow::ensure!(n > 0, "no ROUTE cases parsed");
        anyhow::ensure!(worst3 < 1e-12, "router weights disagree by {worst3:.3e}");
        println!("PASS: {n} router cases agree with numpy (indices identical, weights within {worst3:.3e})");
    }
    Ok(())
}
