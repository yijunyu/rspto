//! ONE REAL KDA BLOCK of GLM 5.3, on real weights, on the CPU.
//!
//! This is the last step before a forward pass: the schedule says block 0 is KDA/Dense, the block's pieces are
//! assembled in `kda_block`, and the projections are certified kernels on the device -- so the one thing never
//! tried is the assembly on the CHECKPOINT'S OWN TENSORS.
//!
//! What it can prove without a reference implementation: the projections produce the widths the file states, the
//! block produces a finite output of the right shape, and the whole chain is deterministic. What it CANNOT prove
//! is that the numbers match GLM 5.3 -- there is no reference here, and claiming otherwise would be the
//! over-credit this campaign has removed four times.
//!
//! usage: glm53_block0 <gguf>

use engine_core::gguf::GgufFile;
use engine_core::glm53_plan::Attn;
use engine_core::glm5_ref::DefaultsGlm5;
use engine_core::glm5_stream::ShardedGguf;
use std::path::PathBuf;


/// ONE TOKEN through an MLA block. With a single position the attention over that position is the identity on
/// `v`, so the block reduces to its four certified projections plus the norms -- which is why a decode-shaped
/// MLA block is tractable while a prefill one is not.
fn mla_block_1token(g: &ShardedGguf, b: usize, x: &[f64], d: usize, eps: f64) -> anyhow::Result<Vec<f64>> {
    // ROUND 477: ONE MLA PATH, NOT TWO. This used to call `mla_block::mla_1token`, a second
    // implementation of what `mla_n` already computes at n = 1 -- and round 475's missing
    // `attn_kv_a_norm` had been hiding in it, in the same shape it hid in `mla_n` (a parameter
    // named for a norm that held only a width). The two are the SAME arithmetic: `absorb_v`'s
    // slab index `h*hd*lat + r*lat + c` equals the flat `(h*hd + r)*lat + c`, and softmax over a
    // single key is exactly 1.0 so the query cannot reach the output. Retiring the duplicate also
    // brings the one-token case under the round-476 full-chain oracle for free.
    //
    // `mla_n` applies the leading `attn_norm` itself, so the RAW hidden state is handed over --
    // this function no longer norms it first.
    let norm_w = engine_core::model_names::dequant_any(&g, b, "norm")?;
    let q_a = engine_core::model_names::dequant_any(&g, b, "q_a")?;
    let q_a_norm = engine_core::model_names::dequant_any(&g, b, "q_a_norm")?;
    let q_b = engine_core::model_names::dequant_any(&g, b, "q_b")?;
    let kv_a = engine_core::model_names::dequant_any(&g, b, "kv_a_mqa")?;
    // ROUND 475: the latent width is `attn_kv_a_norm`'s own, and its VALUES are the norm.
    let kv_a_norm = engine_core::model_names::dequant_any(&g, b, "kv_a_norm")?;
    // `attn_k_b` is needed now and was not before: at one token it cannot change the result, but
    // `mla_n` consumes it on every path, so the tensor stops being unread here.
    let k_b = engine_core::model_names::dequant_any(&g, b, "k_b")?;
    let v_b = engine_core::model_names::dequant_any(&g, b, "v_b")?;
    let out = engine_core::model_names::dequant_any(&g, b, "output")?;
    // THE HEAD COUNT IS THE FILE'S, WITH NO DEFAULT -- see `mla_block::mla_head_count`. It cannot
    // be derived from the tensors: `q_b` gives heads*hd and `k_b` gives hd*lat*heads, the same
    // product twice.
    let heads = engine_core::mla_block::mla_head_count(&g.meta_gguf().meta).ok_or_else(|| {
        anyhow::anyhow!(
            "block {b}: the file carries no `attention.head_count`, so the MLA head count is \
             unknown. mla_n needs it to split attn_k_b / attn_v_b into per-head slabs, and a \
             guessed count yields slabs of the wrong width -- finite numbers and a wrong answer."
        )
    })?;
    let lat = kv_a_norm.len();
    let w = engine_core::mla_block::MlaWeights {
        attn_norm: &norm_w,
        q_a: &q_a,
        q_a_norm: &q_a_norm,
        q_b: &q_b,
        kv_a_mqa: &kv_a,
        kv_a_norm: &kv_a_norm,
        k_b: &k_b,
        v_b: &v_b,
        output: &out,
    };
    let xs = vec![x.to_vec()];
    let ys = engine_core::mla_block::mla_n(&w, &xs, heads, lat, d, eps);
    ys.into_iter().next().ok_or_else(|| anyhow::anyhow!("mla_n returned no row for one token"))
}

/// How many blocks to run: all of them unless GLM53_BLOCKS says otherwise.
fn env_blocks() -> usize {
    std::env::var("GLM53_BLOCKS").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX)
}


/// THE MoE FEED-FORWARD: router -> top-k -> the selected experts -> weighted sum, then the SHARED expert.
///
/// Every shape is the file's: `ffn_gate_inp [d, n_exp]` and `exp_probs_b.bias [n_exp]` route, and the stacked
/// `ffn_{gate,up,down}_exps` hold `n_exp` experts. The shared expert is three `shexp` planes applied
/// unconditionally. GLM's note says 288 experts and 8 used; both are read from the file rather than assumed.




/// DEQUANTISE A TENSOR UNDER EITHER SPELLING.
///
/// GLM 5.3 names the linear projections `kda_q`/`kda_k`/`kda_v`/`kda_output`; Kimi K3 names the same tensors
/// `attn_q`/`attn_k`/`attn_v`/`attn_output`. The forward was GLM-spelled throughout and failed on Kimi with
/// "tensor not found: blk.0.kda_q.weight" -- the same class of mismatch the SCHEDULE hit one round earlier.

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("usage: glm53_block0 <gguf>"))?;
    // TWO CONFIG READERS. `DefaultsGlm5` requires GLM's indexer keys, which Kimi K3's checkpoint does not carry at all --
    // and it took a failed run to learn that rather than assuming the two models shared a config path. DS4_KIMI=1 reads
    // the `kimi-k3.*` keys instead: 93 blocks, 96 heads, kda.head_dim 128, vocab 163840.
    let cfg = if std::env::var_os("DS4_KIMI").is_some() {
        let g = GgufFile::open(&path)?;
        let u = |suffix: &str| -> u32 {
            g.meta
                .iter()
                .find(|(k, _)| k.ends_with(suffix))
                .and_then(|(_, v)| match v {
                    engine_core::gguf::MetaValue::U32(x) => Some(*x),
                    _ => None,
                })
                .unwrap_or(0)
        };
        let f = |suffix: &str| -> f32 {
            g.meta
                .iter()
                .find(|(k, _)| k.ends_with(suffix))
                .and_then(|(_, v)| match v {
                    engine_core::gguf::MetaValue::F32(x) => Some(*x),
                    _ => None,
                })
                .unwrap_or(1e-5)
        };
        // hidden_size is taken from the embedding's own dims rather than from a key Kimi does not carry.
        // THE EMBEDDING IS IN A SHARD, NOT IN SHARD 1. Kimi's shard 1 carries metadata and zero tensors, so reading
        // `token_embd`'s dims from it gave hidden = 0. Scan the other paths too.
        let mut hidden = 0usize;
        let mut extra_paths: Vec<std::path::PathBuf> = std::env::args().skip(2).map(std::path::PathBuf::from).collect();
        extra_paths.insert(0, path.clone());
        for pp in &extra_paths {
            if let Ok(gf) = GgufFile::open(pp) {
                if let Some(t) = gf.tensors.iter().find(|t| t.name == "token_embd.weight") {
                    hidden = t.dims.first().copied().unwrap_or(0) as usize;
                    break;
                }
            }
        }
        println!(
            "kimi config: {} blocks, {} heads, kda head_dim {}, vocab {}, hidden {}, eps {:.1e}",
            u("block_count"),
            u("attention.head_count"),
            u("kda.head_dim"),
            u("vocab_size"),
            hidden,
            f("attention.layer_norm_rms_epsilon")
        );
        DefaultsGlm5 {
            hidden_size: hidden,
            rms_norm_eps: f("attention.layer_norm_rms_epsilon"),
            vocab_size: u("vocab_size") as usize,
            num_hidden_layers: u("block_count") as usize,
            ..DefaultsGlm5::from_gguf(&GgufFile::open(std::path::Path::new("/Volumes/Data/models/glm-5.3-flash-gguf/GLM-5.3-Flash-Q2.gguf"))?)?
        }
    } else {
        DefaultsGlm5::from_gguf(&GgufFile::open(&path)?)?
    };
    // THE CONFIG AND THE SCHEDULE COME FROM DIFFERENT SHARDS. Kimi's shard 1 carries the metadata and NO tensors; the block
    // tensors are in 2..13. So the keys are read from the first path and the TENSOR TABLE is merged across all of them --
    // which is what `schedule_of` exists for. Reading both from the first path reported "hidden 0" and "no blk tensors",
    // which were one fact seen twice.
    let all_paths: Vec<PathBuf> = {
        let mut v = vec![path.clone()];
        v.extend(std::env::args().skip(2).map(PathBuf::from));
        v
    };
    let merged_tensors: Vec<engine_core::gguf::TensorInfo> = {
        let mut t = Vec::new();
        for pp in &all_paths {
            match GgufFile::open(pp) {
                Ok(gf) => {
                    println!("  shard {}: {} tensors", pp.file_name().and_then(|n| n.to_str()).unwrap_or("?"), gf.tensors.len());
                    t.extend(gf.tensors);
                }
                Err(e) => println!("  shard {}: FAILED TO OPEN: {e}", pp.display()),
            }
        }
        t
    };
    println!("merged {} tensors from {} shard(s)", merged_tensors.len(), all_paths.len());
    let plan = engine_core::glm53_plan::schedule_of(&merged_tensors)?;
    let expert_scale = engine_core::glm53_ffn::expert_weights_scale(&GgufFile::open(&path)?)?;
    println!("expert_weights_scale = {expert_scale} (read from the file)");
    anyhow::ensure!(plan[0].attn == Attn::Kda, "block 0 is not KDA in this checkpoint");
    println!("config: hidden {} layers {}; block 0 = KDA", cfg.hidden_size, cfg.num_hidden_layers);

    let g = {
        // MULTI-SHARD. A sharded checkpoint (Kimi K3 ships as 14 files, 10 of which are present) cannot be opened by path
        // alone, so any further arguments are treated as additional shards.
        let extra: Vec<PathBuf> = std::env::args().skip(2).map(PathBuf::from).collect();
        if extra.is_empty() {
            ShardedGguf::open(&path)?
        } else {
            let mut all = vec![path.clone()];
            all.extend(extra);
            println!("opening {} shard(s)", all.len());
            ShardedGguf::open_paths(&all)?
        }
    };
    let d = cfg.hidden_size;
    // The tensors the file itself names for block 0 (read, not assumed).
    let wq = engine_core::model_names::dequant_any(&g, 0, "q")?;
    println!("kda_q dequantised: {} values", wq.len());
    // THE HEAD COUNT COMES FROM THE TENSOR. `kda_q` is [d, heads*head_dim]: 8192 for GLM (64 x 128), 12288 for Kimi
    // (96 x 128). A hardcoded 64 refused Kimi's weights with "88080384 not 8192 x 7168" -- and my previous attempt at this
    // line replaced the MLA helper's `heads` instead, which did not compile.
    let heads = wq.len() / (d * 128);
    let head_dim = 128usize;
    anyhow::ensure!(wq.len() == heads * 128 * d, "kda_q is {} not {heads} x 128 x {d}", wq.len());
    anyhow::ensure!(heads * head_dim * d == wq.len(), "kda_q is {wq_len} not {heads} x {head_dim} x {d}", wq_len = wq.len());

    // A deterministic input; the VALUES do not matter, the SHAPES and the finiteness do.
    // THE INPUT: a REAL PROMPT, tokenised by the repository's own tokeniser, embedded through `token_embd`.
    // Before this, every run used a synthetic vector and the token it produced answered nothing. GLM53_PROMPT
    // selects the text; unset falls back to the synthetic vector so the earlier measurements stay reproducible.
    let mut x: Vec<f64> = match std::env::var("GLM53_PROMPT") {
        Ok(prompt) => {
            use engine_core::tokenizer::Vocab;
            let v = Vocab::from_gguf(&GgufFile::open(&path)?)?;
            let ids = v.encode(&prompt);
            println!("prompt {prompt:?} -> {ids:?}");
            anyhow::ensure!(!ids.is_empty(), "the prompt tokenised to nothing");
            // A single-token prompt keeps the block loop's arithmetic identical to every earlier run; a longer one
            // would need a prefill loop the block assembly does not have yet, so it is refused by name.
            anyhow::ensure!(
                ids.len() == 1,
                "the prompt is {} tokens; this decode path takes ONE (a prefill loop is not implemented)",
                ids.len()
            );
            let emb = g.dequant_name("token_embd.weight")?;
            let vocab_cols = emb.len() / d;
            let id = ids[0] as usize;
            anyhow::ensure!(id < vocab_cols, "token {id} is outside the {vocab_cols}-wide embedding");
            let v: Vec<f64> = {
                // ROUND 488: THE ROW, NOT THE COLUMN. This read used to be `emb[c * vocab_cols + id]`,
                // the TRANSPOSE of the file's layout, and it contradicted this very file: `hidden` is
                // taken from `token_embd.weight`'s dims[0] above, so dims[0] is the FAST axis and the
                // plane is [vocab][hidden] -- token `id`'s channel `c` is at `id * hidden + c`, which
                // is also how glm5_stream's embed gather and the tied head both read it.
                //
                // Every token this driver produced from a REAL prompt came from a garbage vector
                // assembled out of one channel of 4096 different tokens. It did not affect the
                // synthetic-input runs (rounds 477-483), which is why it survived: the fallback vector
                // never touches the embedding at all.
                let v: Vec<f64> = (0..d).map(|c| emb[id * d + c] as f64).collect();
                if std::env::var_os("KDA_INTER").is_some() {
                    println!("EMB decode: token {id}, d {d}, cols {vocab_cols}, first {:?}", &v[..3]);
                }
                v
            };
            if std::env::var_os("KDA_INTER").is_some() {
                println!("EMB decode: token {id}, d {d}, cols {vocab_cols}, first {:?}", &v[..3]);
            }
            v
        }
        Err(_) => (0..d).map(|i| ((i % 11) as f64 - 5.0) * 0.01).collect(),
    };
    // HYPER-CONNECTIONS, when GLM53_HC=1: the residual becomes N parallel streams that are mixed per sublayer by a
    // Sinkhorn-normalised 4x4 matrix predicted from the state (`hc_attn_fn/base/scale`). Without the flag the driver adds
    // the residual directly, which is what every earlier token was produced with.
    // ROUND 495: THE FILE'S VALUES, NOT THREE LITERALS. The count, the Sinkhorn iteration count and
    // the epsilon are all declared -- `glm5-next.hyper_connection.{count, sinkhorn_iterations,
    // epsilon}` = 4, 20, 1e-6 -- and this driver hard-coded 4, 20 and 1e-8. Two of the three
    // happened to match, which is exactly why the third survived: a literal that agrees with the
    // file is indistinguishable from a literal that does not until someone reads both.
    let hc_declared = engine_core::gguf::meta_u32(g.meta_gguf(), &["glm5-next.hyper_connection.count"]);
    let hc_n: usize = if std::env::var_os("GLM53_HC").is_some() {
        hc_declared.unwrap_or(4) as usize
    } else {
        1
    };
    let mut streams: Vec<Vec<f64>> = vec![x.clone(); hc_n];
    let hc_eps = engine_core::gguf::meta_f32(g.meta_gguf(), &["glm5-next.hyper_connection.epsilon"])
        .unwrap_or(1e-6) as f64;
    let hc_iters: usize =
        engine_core::gguf::meta_u32(g.meta_gguf(), &["glm5-next.hyper_connection.sinkhorn_iterations"])
            .unwrap_or(20) as usize;
    if hc_n > 1 {
        println!("hyper-connections: {hc_n} streams, {hc_iters} Sinkhorn iterations, eps {hc_eps:e} (all from the file)");
    }

    // 8192-wide projections from the real weight matrix (f64, one row at a time).
    let proj = |w: &[f32]| -> Vec<f64> {
        (0..heads * head_dim)
            .map(|r| (0..d).map(|c| w[r * d + c] as f64 * x[c]).sum())
            .collect()
    };
    let q = proj(&wq);
    let k = proj(&engine_core::model_names::dequant_any(&g, 0, "k")?);
    let v = proj(&engine_core::model_names::dequant_any(&g, 0, "v")?);
    println!("projections: q {} k {} v {}", q.len(), k.len(), v.len());

    // ROUND 459: the o_norm weight is LOADED PER BLOCK at the call site below; this
    // outer placeholder of ones was what every block actually used until round 459.
    // THE BLOCK'S REAL STRUCTURE: attn_norm -> KDA -> output projection -> residual add. GLM 5.3's leading
    // blocks are KDA/Dense (read from the file), so the chain runs until the first MLA block and no further --
    // a partial chain that says where it stopped is worth more than one that guesses.
    println!("running blocks 0..{} of {}", plan.len().min(4), plan.len());
    let mut moe_used = 0usize;
    let t0 = std::time::Instant::now();
    // THE TRUNK, NOT THE FILE. `glm5-next.block_count = 46` but `trunk_block_count = 45`: the last block is not
    // part of the decode trunk, and running 46 puts one extra block in the residual stream. Found by auditing
    // every metadata key against the implementation (skill rule 13c), not by any arithmetic check.
    let trunk = std::env::var("GLM53_TRUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(45usize);
    let upto = plan.len().min(trunk).min(env_blocks());
    println!("trunk: {upto} of {} blocks (block_count 46, trunk_block_count {trunk})", plan.len());
    for b in 0..upto {
        // THE STREAMS BECOME THE BLOCK'S INPUT when hyper-connections are on.
        //
        // B23: ONE `predict` PER BLOCK FOR THE ATTENTION SUBLAYER, hoisted to here. Both arms used to re-read the three
        // `hc_attn_*` tensors and call `predict` a second time on the SAME, unmodified `streams` -- an identical result
        // for a second dequant of a 393216-value BF16 tensor and a second [24, 16384] matvec. Holding one `Params` is
        // safe precisely because nothing writes `streams` between the collapse and the advance, which is also why the
        // duplication was invisible: it could never disagree.
        let mut attn_hp = None;
        if hc_n > 1 {
            let f = g.dequant_name(&format!("blk.{b}.hc_attn_fn.weight"))?;
            let base = g.dequant_name(&format!("blk.{b}.hc_attn_base.weight"))?;
            let sc = g.dequant_name(&format!("blk.{b}.hc_attn_scale.weight"))?;
            let hp = engine_core::hyper_connection::Params::predict(&f, &base, &sc, &streams, hc_n, hc_iters, hc_eps);
            x = hp.block_input(&streams, hc_n);
            attn_hp = Some(hp);
        }
        if plan[b].attn == Attn::Mla {
            let op = mla_block_1token(&g, b, &x, d, cfg.rms_norm_eps as f64)?;
            // ROUND 490: the rms of the ATTENTION OUTPUT, not of the post-residual state, so it is
            // directly comparable with the stream's own `attn rms` line. Round 489 localised a 40%
            // divergence to this block and ruled out its KIND as the cause; this number says which
            // HALF of the block carries it.
            let orms = (op.iter().map(|v| v * v).sum::<f64>() / d as f64).sqrt();
            println!("MLA-TENSOR decode blk{b}: attn rms {orms:.4} first {:?}", &op[..3]);
            for i in 0..d { x[i] += op[i]; }
            if let Some(hp) = attn_hp.as_ref() {
                // `next_state` IS `hc_post`: `post[i]*block_out + sum_j comb[i][j]*state[j]`. Passing `x` here -- which is
                // already `xin + op` -- counts `xin` a SECOND time through `comb`. The block output is `op`.
                streams = hp.next_state(&streams, &op, hc_n);
            }
            // ROUND 491: THIS PRINT IS POST-ATTENTION, NOT POST-BLOCK -- the FFN runs below, after it.
            // Rounds 489 and 490 diffed it against the stream's post-FFN line and called the gap a
            // model divergence. It was the INSTRUMENT: at a late block the residual is large and the
            // FFN contribution is a couple of per cent of it, so the two quantities looked equal; at
            // block 3 the residual was 0.0296 and the FFN was the dominant term, so the same mismatch
            // read as 40%. Relabelled, and a post-block line added after the FFN below so the two
            // sides compare the same quantity.
            let rms = (x.iter().map(|v| v * v).sum::<f64>() / d as f64).sqrt();
            println!("block {b}: MLA post-attn rms {rms:.4}  ({:.1}s)", t0.elapsed().as_secs_f64());
            if b <= 4 { println!("BLK{b}-TENSOR decode (MLA): {:?}", &x[..3]); }
            anyhow::ensure!(x.iter().all(|v| v.is_finite()), "the residual after MLA block {b} is not finite");
            // THE FFN IS NOT OPTIONAL ON AN MLA BLOCK. `continue` used to skip straight to the next block, so every
            // MLA block ran its attention and NOT its feed-forward -- which is why this driver and the prefill driver
            // disagreed by 40x on the logit. The `continue` was written to skip the KDA code below, not the FFN.
            // B22: THE MLA FFN HAD NO HYPER-CONNECTION EITHER -- the same wrap as the KDA branch, the same differencing trick.
            let mut ffn_hp = None;
            let mut ffn_x0: Vec<f64> = Vec::new();
            if hc_n > 1 {
                let f = g.dequant_name(&format!("blk.{b}.hc_ffn_fn.weight"))?;
                let base = g.dequant_name(&format!("blk.{b}.hc_ffn_base.weight"))?;
                let sc = g.dequant_name(&format!("blk.{b}.hc_ffn_scale.weight"))?;
                let hp = engine_core::hyper_connection::Params::predict(&f, &base, &sc, &streams, hc_n, hc_iters, hc_eps);
                x = hp.block_input(&streams, hc_n);
                ffn_x0 = x.clone();
                ffn_hp = Some(hp);
            }
            match plan[b].ffn {
                engine_core::glm53_plan::Ffn::Dense => {
                    let fnorm_w = g.dequant_name(&format!("blk.{b}.ffn_norm.weight"))?;
                    let fnw: Vec<f64> = fnorm_w.iter().map(|v| *v as f64).collect();
                    let fin = engine_core::kda_block::gated_rms_norm(&x, &fnw, &vec![1.0f64; d], cfg.rms_norm_eps as f64);
                    let wg = g.dequant_name(&format!("blk.{b}.ffn_gate.weight"))?;
                    let wu = g.dequant_name(&format!("blk.{b}.ffn_up.weight"))?;
                    let wd = g.dequant_name(&format!("blk.{b}.ffn_down.weight"))?;
                    let inter = wg.len() / d;
                    let gv: Vec<f64> = (0..inter).map(|r| (0..d).map(|c| wg[r * d + c] as f64 * fin[c]).sum()).collect();
                    let uv: Vec<f64> = (0..inter).map(|r| (0..d).map(|c| wu[r * d + c] as f64 * fin[c]).sum()).collect();
                    let act: Vec<f64> = gv.iter().zip(&uv).map(|(a, bb)| (a / (1.0 + (-a).exp())) * bb).collect();
                    for r in 0..d {
                        let mut acc = 0.0;
                        for c in 0..act.len() { acc += wd[r * act.len() + c] as f64 * act[c]; }
                        x[r] += acc;
                    }
                }
                engine_core::glm53_plan::Ffn::Moe => {
                    let (dn, used) = engine_core::glm53_ffn::moe_ffn(&g, expert_scale, b, &x, d, cfg.rms_norm_eps as f64)?;
                    // ROUND 490: the MoE OUTPUT's own rms. The attention halves of block 3 agree to
                    // four decimals (0.4465 on both sides) while the post-block states differ by 40%,
                    // so the divergence is in THIS half. `moe_ffn` and the stream's `moe_stream` are
                    // two separate implementations of it, and this is the first number that compares
                    // them directly rather than through the residual.
                    let drms = (dn.iter().map(|v| v * v).sum::<f64>() / d as f64).sqrt();
                    println!("MOE blk{b}: out rms {drms:.4} experts {used} first {:?}", &dn[..3]);
                    for i in 0..d { x[i] += dn[i]; }
                    moe_used = used;
                }
                engine_core::glm53_plan::Ffn::None => {}
            }
            if let Some(hp) = ffn_hp {
                let ffn_out: Vec<f64> = x.iter().zip(&ffn_x0).map(|(a, b)| a - b).collect();
                streams = hp.next_state(&streams, &ffn_out, hc_n);
            }
            // ROUND 491: the POST-BLOCK rms, in the same form the KDA arm prints, so an MLA block
            // and a KDA block report the same quantity and the cross-implementation diff is valid.
            let prms = (x.iter().map(|v| v * v).sum::<f64>() / d as f64).sqrt();
            println!("block {b}: rms {prms:.4}  ({:.1}s)", t0.elapsed().as_secs_f64());
            continue;
        }
        // B22: THE KDA BRANCH HAD NO HYPER-CONNECTION AT ALL. The reference applies `hc_mixes`/`hc_pre` before EVERY sublayer,
        // on every block; only the MLA branch did, so KDA blocks carried `streams` forward untouched.
        //
        // B23: `x` IS ALREADY `attn_hp`'s collapse -- the hoisted block above did it. This arm used to repeat the whole
        // predict + block_input, which is why the KDA path paid for the attention coefficients twice.
        let kda_hp = attn_hp;
        // ROUND 483: THE SECOND COPY OF THE ASSEMBLY IS GONE. This arm used to carry its own
        // input norm, projections, f-gate, beta, output-gate pair, BlockParams, conv tap reversal
        // and output projection -- the same code `prefill_kda` carried, which is how round 452
        // found the write strength read transposed in one of them and not the other. Both now call
        // `kda_block::kda_n`, so there is one place to test and one place to fix.
        //
        // The input norm is still read by its LITERAL name here, while `prefill_kda` asks the role
        // resolver for "norm". Round 483 did not verify that the two resolve to the same tensor;
        // changing it would have confounded this round's regression check.
        let norm_w = g.dequant_name(&format!("blk.{b}.attn_norm.weight"))?;
        let pick = |role: &str| engine_core::model_names::dequant_any(&g, b, role);
        let (wq, wk, wv) = (pick("q")?, pick("k")?, pick("v")?);
        let (qc, kc, vc) = (pick("q_conv")?, pick("k_conv")?, pick("v_conv")?);
        // ROUND 464: `ssm_a` holds `-exp(A_log)`, not `A_log` -- see `load_a_log`.
        let a_log: Vec<f32> = engine_core::model_names::load_a_log(&g, b, heads)?
            .iter()
            .map(|v| *v as f32)
            .collect();
        let dt = pick("dt_bias")?;
        let beta_w = pick("beta")?;
        let (fa, fb) = (pick("f_a")?, pick("f_b")?);
        let onw = pick("o_norm")?;
        let wo = pick("output")?;
        // THE OUTPUT GATE'S SHAPE SAYS WHICH MODEL: GLM factorises it, Kimi applies one matrix.
        let direct = pick("g").ok();
        let (ga, gb) = match &direct {
            Some(_) => (Vec::new(), Vec::new()),
            None => (pick("g_a")?, pick("g_b")?),
        };
        let out_gate = match &direct {
            Some(wg) => engine_core::kda_block::KdaOutGate::Direct(wg),
            None => engine_core::kda_block::KdaOutGate::LowRank { a: &ga, b: &gb },
        };
        // ROUND 450: READ the gate lower bound, do not assume it. This checkpoint carries
        // `glm5-next.linear_attention.gate_lower_bound = -5.0`, and that key selects a DIFFERENT
        // decay form in `kda_block::step` -- sigmoid, no softplus.
        let glb = g
            .meta_gguf()
            .meta
            .iter()
            .find(|(k, _)| k.ends_with("linear_attention.gate_lower_bound"))
            .and_then(|(_, v)| match v {
                engine_core::gguf::MetaValue::F32(x) => Some(*x as f64),
                _ => None,
            });
        let kw = engine_core::kda_block::KdaWeights {
            attn_norm: &norm_w,
            q: &wq, k: &wk, v: &wv,
            q_conv: &qc, k_conv: &kc, v_conv: &vc,
            a_log: &a_log, dt_bias: &dt, beta: &beta_w,
            f_a: &fa, f_b: &fb, o_norm: &onw,
            out_gate,
            output: &wo,
        };
        // ONE token, a fresh state: this driver evaluates position zero only. A decode
        // continuation carries the state out instead -- the same call, a different state.
        let op = engine_core::kda_block::kda_n(
            &kw,
            std::slice::from_ref(&x),
            heads,
            head_dim,
            d,
            cfg.rms_norm_eps as f64,
            glb,
            &mut engine_core::kda_block::KdaState::new(heads, head_dim),
            None,
        )
        .into_iter()
        .next()
        .expect("kda_n returns one row per input token");
        if std::env::var_os("CONST_DBG").is_some() {
            println!("CONST decode blk{b}: block_out {:?}", &op[..3]);
        }
        anyhow::ensure!(op.iter().all(|v| v.is_finite()), "block {b} produced a non-finite value");
        // SPLIT READ FROM DEQUANT. The per-block time grows with depth (100s -> 172s -> 309s) and MADV_DONTNEED did not fix
        // it (iteration 273), so the next question is WHICH half grows: mmap page-in (I/O) or IQ1_S -> f32 (CPU).
        if std::env::var_os("DS4_GLM_PROF").is_some() {
            let (rd, dq, bytes, calls) = engine_core::glm5_stream::glm_prof_report();
            println!(
                "  blk{b} prof: read {:.2}s  dequant {:.2}s  {:.1} MB in {calls} calls",
                rd / 1e3, dq / 1e3, bytes as f64 / 1e6
            );
            engine_core::glm5_stream::glm_prof_reset();
        }
        // RELEASE THIS BLOCK'S PAGES. Without it the page cache evicts what the NEXT block needs and every block re-reads
        // from the SSD once the model exceeds RAM (Kimi: 100s -> 172s -> 327s per block).
        if std::env::var_os("DS4_RELEASE_PAGES").is_some() {
            let freed = g.advice_release_prefix(&format!("blk.{b}."));
            println!("  released {:.1} MB of block {b} pages", freed as f64 / 1e6);
        }
        for i in 0..d { x[i] += op[i]; }
        if let Some(hp) = kda_hp {
            // `next_state` is `hc_post`; the block output is `op`, not `x` (which is already `xin + op`)
            streams = hp.next_state(&streams, &op, hc_n);
        }
        // THE DENSE FFN, when the block has one: ffn_norm -> gate/up -> SiLU -> down -> residual. GLM's leading
        // blocks carry `ffn_gate`/`ffn_up`/`ffn_down` at 12288 wide; the MoE blocks carry stacked experts instead,
        // which are NOT implemented, so their FFN is skipped and SAID so.
        // B22: THE FFN HAD NO HYPER-CONNECTION EITHER. The reference applies `hc_mixes`/`hc_pre` before the FFN and
        // `hc_post` after it, exactly as it does for attention. `ffn_x0` captures the input so the FFN's OUTPUT can be
        // recovered by differencing without rewriting each branch's `x[i] += ...`.
        let mut ffn_hp = None;
        let mut ffn_x0: Vec<f64> = Vec::new();
        if hc_n > 1 {
            let f = g.dequant_name(&format!("blk.{b}.hc_ffn_fn.weight"))?;
            let base = g.dequant_name(&format!("blk.{b}.hc_ffn_base.weight"))?;
            let sc = g.dequant_name(&format!("blk.{b}.hc_ffn_scale.weight"))?;
            let hp = engine_core::hyper_connection::Params::predict(&f, &base, &sc, &streams, hc_n, hc_iters, hc_eps);
            x = hp.block_input(&streams, hc_n);
            ffn_x0 = x.clone();
            ffn_hp = Some(hp);
        }
        if plan[b].ffn == engine_core::glm53_plan::Ffn::Dense {
            let fnorm_w = g.dequant_name(&format!("blk.{b}.ffn_norm.weight"))?;
            let fin = engine_core::kda_block::gated_rms_norm(&x, &fnorm_w.iter().map(|v| *v as f64).collect::<Vec<_>>(), &vec![1.0f64; d], cfg.rms_norm_eps as f64);
            let wg = g.dequant_name(&format!("blk.{b}.ffn_gate.weight"))?;
            let wu = g.dequant_name(&format!("blk.{b}.ffn_up.weight"))?;
            let wd = g.dequant_name(&format!("blk.{b}.ffn_down.weight"))?;
            let inter = wg.len() / d;
            let g_: Vec<f64> = (0..inter).map(|r| (0..d).map(|c| wg[r * d + c] as f64 * fin[c]).sum()).collect();
            let u_: Vec<f64> = (0..inter).map(|r| (0..d).map(|c| wu[r * d + c] as f64 * fin[c]).sum()).collect();
            let act: Vec<f64> = g_.iter().zip(&u_).map(|(a, b_)| (a / (1.0 + (-a).exp())) * b_).collect();
            let dn: Vec<f64> = (0..d).map(|r| (0..act.len()).map(|c| wd[r * act.len() + c] as f64 * act[c]).sum()).collect();
            for i in 0..d { x[i] += dn[i]; }
        } else if plan[b].ffn == engine_core::glm53_plan::Ffn::Moe {
            let (dn, used) = engine_core::glm53_ffn::moe_ffn(&g, expert_scale, b, &x, d, cfg.rms_norm_eps as f64)?;
            for i in 0..d { x[i] += dn[i]; }
            moe_used = used;
        } else {
            println!("  block {b}: FFN is {:?} -- skipped", plan[b].ffn);
        }
        if let Some(hp) = ffn_hp {
            // the FFN's output is `x - x0`; `next_state` is `hc_post` and takes the OUTPUT, not the incremented vector
            let ffn_out: Vec<f64> = x.iter().zip(&ffn_x0).map(|(a, b)| a - b).collect();
            streams = hp.next_state(&streams, &ffn_out, hc_n);
        }
        let rms = (x.iter().map(|v| v * v).sum::<f64>() / d as f64).sqrt();
        println!("block {b}: rms {rms:.4}  ({:.1}s)", t0.elapsed().as_secs_f64());
        if b <= 5 { println!("BLK{b}-TENSOR decode: {:?}", &x[..3]); }
        if b == 5 { println!("FINAL-VEC decode: {:?}", &x[..4]); }
        anyhow::ensure!(x.iter().all(|v| v.is_finite()), "the residual after block {b} is not finite");
        anyhow::ensure!(rms > 0.0, "the residual after block {b} is all zero");
    }
    // THE HEAD. GLM 5.3 TIES it to the embedding: `token_embd.weight [4096, 154880]`. The final norm is applied
    // first if the checkpoint carries one by that name -- checked, not assumed.
    let out_norm = g.dequant_name("output_norm.weight").ok();
    let xf = match &out_norm {
        Some(w) => engine_core::kda_block::gated_rms_norm(
            &x, &w.iter().map(|v| *v as f64).collect::<Vec<_>>(), &vec![1.0f64; d], cfg.rms_norm_eps as f64),
        None => {
            println!("no output_norm.weight in this checkpoint -- the trunk output is used as-is");
            x.clone()
        }
    };
    // ROUND 492: THE HEAD IS NOT TIED IN THIS CHECKPOINT. This read used to be
    // `token_embd.weight` with a printed claim of "tied embedding". The file ships BOTH
    // `token_embd.weight` and `output.weight`, each [4096, 154880] and Q8_0, so the output
    // projection is its OWN trained matrix and the embedding is not reused as the head. The
    // streaming engine reads `output.weight` (its "lm_head" name maps there); this driver read the
    // embedding and then asserted the tie in a println, which is how the mistake survived -- the
    // claim was printed, never checked against the tensor list.
    //
    // Everything downstream of the trunk was therefore invalid in this driver: its logits, its
    // top-5 and its token. Rounds 488-491 compared its TOKEN with the stream's and recorded the
    // disagreement; that disagreement was this.
    let head = g.dequant_name("output.weight")?;
    let vocab = head.len() / d;
    println!("head: output.weight, {vocab} outputs (NOT tied -- token_embd is a separate tensor)");
    anyhow::ensure!(vocab == cfg.vocab_size, "head is {vocab} wide, config says {}", cfg.vocab_size);
    let t1 = std::time::Instant::now();
    let mut best = (f64::NEG_INFINITY, 0usize);
    let mut checked = 0usize;
    // ROUND 492: running moments and a 5-slot top list, so the flatness question costs one pass.
    let mut lsum = 0.0f64;
    let mut lsq = 0.0f64;
    let mut top5: Vec<(f64, usize)> = Vec::with_capacity(6);
    for r in 0..vocab {
        let mut acc = 0.0f64;
        for c in 0..d {
            acc += head[r * d + c] as f64 * xf[c];
        }
        if !acc.is_finite() {
            // one non-finite logit would make the argmax meaningless, so it is a refusal, not a warning
            anyhow::bail!("logit {r} is not finite");
        }
        checked += 1;
        if acc > best.0 {
            best = (acc, r);
        }
        // ROUND 492: QUANTIFY THE FLATNESS, do not assert it. Round 491 cleared all 45 blocks to
        // within 1.15% and the two implementations STILL pick different tokens, which is only
        // possible if the top logits are nearly tied. The top-5 and the distribution's own spread
        // say whether that is so: a trained head's argmax normally stands many standard deviations
        // clear of the mean, and a flat one is the signature of a mis-specified model rather than of
        // a wrong argmax.
        lsum += acc;
        lsq += acc * acc;
        if top5.len() < 5 || acc > top5[top5.len() - 1].0 {
            top5.push((acc, r));
            top5.sort_by(|a, b_| b_.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            top5.truncate(5);
        }
    }
    let lmean = lsum / vocab as f64;
    let lstd = (lsq / vocab as f64 - lmean * lmean).max(0.0).sqrt();
    println!(
        "LOGITS mean {lmean:.4} std {lstd:.4} top1-z {:.2} top1-top2 {:.4} ({:.2} sigma)",
        (top5[0].0 - lmean) / lstd.max(1e-12),
        top5[0].0 - top5[1].0,
        (top5[0].0 - top5[1].0) / lstd.max(1e-12)
    );
    println!("LOGITS top5 {:?}", top5.iter().map(|(v, r)| (*r, (v * 1e4).round() / 1e4)).collect::<Vec<_>>());
    anyhow::ensure!(checked == vocab, "only {checked} of {vocab} logits were computed");
    println!("logits: {checked} finite, best {:.4} at id {} (MoE used {moe_used} experts per block)", best.0, best.1);
    // THE LABEL NAMES THE MODEL THAT WAS LOADED, not the one the config reader is named after. A Kimi run printed
    // "TOKEN from GLM 5.3" for a whole round because the string was hardcoded beside a shared code path.
    let model = if std::env::var_os("DS4_KIMI").is_some() { "Kimi K3" } else { "GLM 5.3" };
    println!("TOKEN from {model}: {} (vocab {vocab})  ({:.1}s)", best.1, t1.elapsed().as_secs_f64());
    anyhow::ensure!(best.1 < vocab, "token id outside the vocabulary");
    // ROUND 460: THE INVENTORY CONTROL. Every tensor each block DECLARES that this
    // run never dequantised. Empty is the expected answer; a name here is either a
    // tensor the architecture does not use or one the code SILENTLY SKIPS, which is
    // what `kda_o_norm.weight` was for sixteen rounds. It needs no oracle, which is
    // why it exists: the three preceding divergences were each in bounds and finite
    // under the wrong reading, so no check that existed could see them.
    let n_reported = plan.len().min(env_blocks());
    let mut unread_total = 0usize;
    for b in 0..n_reported {
        let unread = g.declared_but_unread(&format!("blk.{b}."));
        if !unread.is_empty() {
            unread_total += unread.len();
            println!("UNREAD blk{b} ({:?}): {}", plan[b].attn, unread.join(" "));
        }
    }
    println!("UNREAD total across {n_reported} blocks: {unread_total}");
    println!("PASS: {model} produced a token from its own weights, through the assembled blocks and its own head");
    Ok(())
}
