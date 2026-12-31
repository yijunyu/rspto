//! Generate tokens from the REAL GLM 5.3 checkpoint through the engine's own streaming decode.
//!
//! Item (4): "the same for GLM 5.3 ... once their weights are on the host". The weights arrived, the
//! engine reads the container and derives its own config (iteration 124), and `decode_step` dequantises
//! per tensor from a `ShardedGguf` -- so 96.5 GB never has to be resident.
//!
//! usage: glm53_token <gguf> [n_tokens] [prompt_token]

use engine_core::gguf::GgufFile;
use engine_core::glm5_ref::DefaultsGlm5;
use engine_core::glm5_stream::{decode_step, Glm5KvCache, ShardedGguf};
use std::path::PathBuf;

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv { bv = x; best = i; }
    }
    best
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).map(PathBuf::from)
        .ok_or_else(|| anyhow::anyhow!("usage: glm53_token <gguf> [n] [prompt]"))?;
    let n_tok: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(3);
    // ROUND 493: a comma-separated PROMPT, not a single token. The checkpoint declares
    // `tokenizer.ggml.bos_token_id = 154822` ('[gMASK]') and its chat template opens with
    // '[gMASK]<sop>' -- 154822 then 154824 -- so a sequence beginning with a bare content token is
    // one this model never saw in training, and its first prediction is off-distribution by
    // construction. Measuring that prediction honestly needs the declared prefix fed through first,
    // exactly as the serve path prefills: one `decode_step` per token, logits discarded until the
    // last, which is the one whose distribution we read.
    let prompt: Vec<usize> = std::env::args()
        .nth(3)
        .map(|s| s.split(',').filter_map(|p| p.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![1usize]);
    anyhow::ensure!(!prompt.is_empty(), "the prompt parsed to no tokens");

    let cfg = DefaultsGlm5::from_gguf(&GgufFile::open(&path)?)?;
    println!("config: {} layers, hidden {}, vocab {}", cfg.num_hidden_layers, cfg.hidden_size, cfg.vocab_size);

    let g = ShardedGguf::open(&path)?;
    // The KV cache is sized for the TRANSFORMER layers the decode loop walks.
    // ROUND 496: THE TRUNK, NOT EVERY BLOCK. `decode_step` walks `cache.layers.len()` blocks, so
    // sizing the cache from `num_hidden_layers` made this example run the multi-token-prediction
    // head as a 46th trunk block -- it carries a full MLA attention and a full MoE FFN, so the
    // result was finite and plausible rather than an error, and every measurement taken through
    // this example from round 484 on carried that extra block. `n_transformer_layers` is what the
    // serve path has used throughout.
    let n_layers = engine_core::glm5_stream::n_transformer_layers(&cfg, &g);
    println!("trunk: {n_layers} of {} blocks", cfg.num_hidden_layers);
    let mut cache = Glm5KvCache::new(n_layers);

    for (i, p) in prompt[..prompt.len() - 1].iter().enumerate() {
        let _ = decode_step(*p, &cfg, &g, &mut cache, None)?;
        println!("prefill {i}: {p}");
    }
    let mut tok = *prompt.last().expect("checked non-empty above");
    let t0 = std::time::Instant::now();
    let mut generated = Vec::new();
    for step in 0..n_tok {
        let t = std::time::Instant::now();
        let logits = decode_step(tok, &cfg, &g, &mut cache, None)?;
        anyhow::ensure!(logits.len() == cfg.vocab_size, "logits {} != vocab {}", logits.len(), cfg.vocab_size);
        let finite = logits.iter().filter(|x| x.is_finite()).count();
        anyhow::ensure!(finite == logits.len(), "{} of {} logits are not finite", logits.len() - finite, logits.len());
        // ROUND 492: the same flatness report the f64 driver prints, in the same form, so the two
        // distributions are comparable and not just their argmaxes.
        {
            let n = logits.len() as f64;
            let mean: f64 = logits.iter().map(|v| *v as f64).sum::<f64>() / n;
            let var: f64 = logits.iter().map(|v| (*v as f64 - mean) * (*v as f64 - mean)).sum::<f64>() / n;
            let std = var.max(0.0).sqrt();
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap_or(std::cmp::Ordering::Equal));
            let t: Vec<(usize, f64)> = idx[..5].iter().map(|r| (*r, (logits[*r] as f64 * 1e4).round() / 1e4)).collect();
            let g1 = logits[idx[0]] as f64 - logits[idx[1]] as f64;
            println!(
                "LOGITS mean {mean:.4} std {std:.4} top1-z {:.2} top1-top2 {g1:.4} ({:.2} sigma)",
                (logits[idx[0]] as f64 - mean) / std.max(1e-12),
                g1 / std.max(1e-12)
            );
            println!("LOGITS top5 {t:?}");
        }
        let next = argmax(&logits);
        generated.push(next);
        println!("step {step}: in {tok} -> out {next}   ({:.1}s)", t.elapsed().as_secs_f64());
        tok = next;
    }
    println!("generated {:?} in {:.1}s total", generated, t0.elapsed().as_secs_f64());
    anyhow::ensure!(!generated.is_empty(), "no tokens generated");
    anyhow::ensure!(generated.iter().all(|&t| t < cfg.vocab_size), "a token id exceeded the vocabulary");
    println!("PASS: GLM 5.3 generated tokens through the engine's streaming decode");
    Ok(())
}
