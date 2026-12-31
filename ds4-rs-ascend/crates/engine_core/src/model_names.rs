//! ONE PLACE FOR A MODEL'S NAMING.
//!
//! GLM 5.3 and Kimi K3 carry the same tensors under different names, and every driver that loads them needs to know both:
//!
//! ```text
//!                     GLM 5.3                     Kimi K3
//!   projections       kda_q/k/v/output            attn_q/k/v/output
//!   a_log             kda_a_log.weight            ssm_a          (no .weight)
//!   dt_bias           kda_dt_bias.weight          ssm_dt.bias
//!   beta              kda_beta.weight             ssm_beta.weight
//!   convs             kda_q_conv                  ssm_conv1d_q
//!   f gate            kda_f_a / kda_f_b           ssm_f_a / ssm_f_b
//!   OUTPUT gate       kda_g_a + kda_g_b (LOW-RANK)  ssm_g          (DIRECT)
//! ```
//!
//! This lived in the decode driver only, so the prefill could not serve Kimi at all, and the two copies of the naming could
//! drift. It is here so there is one copy.

use crate::glm5_stream::ShardedGguf;

/// Candidate tensor names for `base` in block `b`, in priority order.
///
/// **The candidates are per-base, not per-prefix.** A chain that tries every prefix for every base will eventually return a
/// real tensor from the wrong question -- `ssm_a` reached by a lookup for a `dt_bias` is 96 plausible numbers and no error.
pub fn candidates(b: usize, base: &str) -> Vec<String> {
    match base {
        // ROUND 464: `ssm_a` is NOT a synonym here -- it holds `-exp(A_log)` where this
        // slot wants `A_log`. Load the decay through [`load_a_log`], which normalises
        // both spellings to `A_log`; offering the other name here reads the wrong
        // quantity silently. See `load_a_log` for the measurement and upstream's words.
        "a_log" => vec![format!("blk.{b}.kda_a_log.weight")],
        "dt_bias" => vec![format!("blk.{b}.kda_dt_bias.weight"), format!("blk.{b}.ssm_dt.bias")],
        "beta" => vec![format!("blk.{b}.kda_beta.weight"), format!("blk.{b}.ssm_beta.weight")],
        "g" => vec![format!("blk.{b}.kda_g.weight"), format!("blk.{b}.ssm_g.weight")],
        // ROUND 560: the output norm's Kimi/llama.cpp spelling is `ssm_norm`, NOT `ssm_o_norm`.
        // Without this arm `o_norm` fell through to the generic prefix fallback below, which asks
        // for `blk.N.ssm_o_norm.weight` -- a name no checkpoint writes -- so GLM-5.3-Flash-Q2_K_S
        // refused at block 0 having tried all three generic spellings and found none.
        //
        // The mapping is MEASURED, not assumed, because round 464's trap is in this very file: a
        // plausible synonym can hold a DIFFERENT quantity. Three independent facts pin this one.
        //   1. SHAPE IS THE ROLE'S DEFINITION HERE. `blk.4.ssm_norm.weight` is [128] F32 and the
        //      checkpoint's `glm5-next.kda.head_dim` is 128; `kda_widths` derives head_dim from
        //      this very tensor's own length, so a per-head vector of exactly that length is what
        //      the role means, not merely what it accepts.
        //   2. UPSTREAM APPLIES IT AS A PLAIN MULTIPLY -- `LLM_TENSOR_SSM_NORM` maps to
        //      "blk.%d.ssm_norm" with `GGML_OP_MUL`. Unlike `ssm_a`, which stores `-exp(A_log)`
        //      where `kda_a_log` stores `A_log`, an RMSNorm weight has no transform to differ by.
        //   3. NO COLLISION. These blocks carry no `kda_*` tensor at all, and the only other
        //      short ssm vector, `ssm_a`, is [64] -- a different length, so a wrong hit would be
        //      a shape error rather than silent plausible numbers.
        "o_norm" => vec![format!("blk.{b}.kda_o_norm.weight"), format!("blk.{b}.ssm_norm.weight")],
        "q_conv" | "k_conv" | "v_conv" => {
            let short = &base[..1];
            vec![
                format!("blk.{b}.kda_{base}.weight"),
                format!("blk.{b}.ssm_conv1d_{short}.weight"),
            ]
        }
        other => vec![
            format!("blk.{b}.kda_{other}.weight"),
            format!("blk.{b}.attn_{other}.weight"),
            format!("blk.{b}.ssm_{other}.weight"),
        ],
    }
}

/// THE DECAY PARAMETER, NORMALISED TO ONE CONVENTION (round 464).
///
/// `candidates("a_log")` listed `blk.N.kda_a_log.weight` and `blk.N.ssm_a` as
/// interchangeable spellings. **They are not: they store different quantities.**
///
/// | spelling | what it holds | measured in GLM-5.3-Flash-Q2 |
/// | -------- | ------------- | ---------------------------- |
/// | `kda_a_log.weight` | `A_log` | 64 values, ALL POSITIVE, min 0.349 max 2.099 mean 1.527 |
/// | `ssm_a` | `-exp(A_log)` | upstream states it: *"Decay gate, ssm_a holds -exp(A_log)"* |
///
/// Upstream reads the second spelling (`LLM_TENSOR_SSM_A_NOSCAN` -> `blk.%d.ssm_a`)
/// and multiplies by it directly; this code reads the first and applies `exp()`. Feeding
/// an `ssm_a` through the `kda_a_log` path computes `exp(-exp(A_log))` where `exp(A_log)`
/// was meant -- and nothing would catch it: both spellings are length-`heads` vectors of
/// finite floats, so every shape and finiteness check passes. GLM is unaffected because
/// it carries the log spelling; a Kimi K3 checkpoint spelling it `ssm_a` would be
/// silently and catastrophically wrong.
///
/// This normalises at the loading boundary: whichever spelling the file carries, the
/// return value is `A_log`, so one convention reaches the recurrence. The `ssm_a`
/// conversion is `A_log = ln(-ssm_a)`, which requires `ssm_a < 0` -- asserted rather
/// than assumed, because a non-negative value there means the convention is not the one
/// upstream documents and guessing would repeat the mistake this function exists to fix.
pub fn load_a_log(g: &ShardedGguf, b: usize, heads: usize) -> anyhow::Result<Vec<f64>> {
    let log_name = format!("blk.{b}.kda_a_log.weight");
    if let Ok(v) = g.dequant_name(&log_name) {
        anyhow::ensure!(v.len() == heads, "{log_name} is {} not {heads}", v.len());
        return Ok(v.iter().map(|x| *x as f64).collect());
    }
    let neg_name = format!("blk.{b}.ssm_a");
    let v = g.dequant_name(&neg_name)
        .map_err(|e| anyhow::anyhow!("no decay parameter for block {b}: tried {log_name} and {neg_name}: {e}"))?;
    anyhow::ensure!(v.len() == heads, "{neg_name} is {} not {heads}", v.len());
    let mut out = Vec::with_capacity(v.len());
    for (h, x) in v.iter().enumerate() {
        let x = *x as f64;
        anyhow::ensure!(
            x < 0.0,
            "{neg_name}[{h}] = {x} is not negative, so it does not hold -exp(A_log) as upstream \
             documents. Refusing to guess the convention.");
        out.push((-x).ln());
    }
    Ok(out)
}

/// Dequantise `base` from block `b`, trying the names this model family uses. Returns the last error if none match, so the
/// message names the spellings that were tried rather than only the first.
pub fn dequant_any(g: &ShardedGguf, b: usize, base: &str) -> anyhow::Result<Vec<f32>> {
    let names = candidates(b, base);
    let mut last = None;
    for name in &names {
        match g.dequant_name(name) {
            Ok(v) => return Ok(v),
            Err(e) => {
                if std::env::var_os("SPELL_DEBUG").is_some() {
                    println!("  spelling {name}: {e}");
                }
                last = Some(e);
            }
        }
    }
    Err(last.unwrap_or_else(|| anyhow::anyhow!("no spelling of {base} in block {b}")))
}

#[cfg(test)]
mod tests {

    /// ROUND 464: the two a_log spellings are NOT synonyms.
    #[test]
    fn the_a_log_arm_no_longer_offers_ssm_a_as_a_synonym() {
        let c = candidates(0, "a_log");
        assert!(c.iter().any(|n| n == "blk.0.kda_a_log.weight"));
        assert!(!c.iter().any(|n| n.ends_with("ssm_a")),
            "ssm_a holds -exp(A_log), not A_log; offering it here reads the wrong quantity \
             silently, since both are length-heads vectors of finite floats. Load it through \
             load_a_log, which converts. Got {c:?}");
    }
    use super::*;

    /// THE REGRESSION that cost a round: a resolver that tries every prefix for every base returned `ssm_a` when asked for a
    /// `dt_bias`, and Kimi read a 96-value a_log as a 12288-value dt bias without erroring.
    #[test]
    fn the_candidates_are_per_base_not_per_prefix() {
        for base in ["a_log", "dt_bias", "beta", "g"] {
            let c = candidates(3, base);
            assert!(c.iter().all(|n| n.starts_with("blk.3.")), "{base}: wrong block");
            // every candidate must be one of the names THIS base can have
            for name in &c {
                assert!(
                    name.contains("a_log") || name.contains("ssm_a") || name.contains("dt_bias")
                        || name.contains("ssm_dt") || name.contains("beta") || name.contains("g"),
                    "{base}: candidate {name} does not name {base}"
                );
            }
        }
        // the specific confusion: a dt_bias lookup must never offer ssm_a
        let dt = candidates(0, "dt_bias");
        assert!(!dt.iter().any(|n| n.ends_with("ssm_a")), "dt_bias offered ssm_a: {dt:?}");
        // and an a_log lookup must never offer ssm_dt.bias
        let al = candidates(0, "a_log");
        assert!(!al.iter().any(|n| n.contains("ssm_dt")), "a_log offered ssm_dt: {al:?}");
    }

    /// Both models' spellings are reachable for the shared projections, and the conv alias does not mangle itself.
    #[test]
    fn both_families_spellings_are_reachable() {
        for base in ["q", "k", "v", "output", "f_a", "f_b"] {
            let c = candidates(5, base);
            assert!(c.iter().any(|n| n.contains("kda_")), "{base}: no GLM spelling");
            assert!(c.iter().any(|n| n.contains("attn_") || n.contains("ssm_")), "{base}: no Kimi spelling");
        }
        assert!(candidates(1, "q_conv").contains(&"blk.1.ssm_conv1d_q.weight".to_string()));
        assert!(candidates(1, "v_conv").contains(&"blk.1.ssm_conv1d_v.weight".to_string()));
        // a chained `replace` once produced "ssm1d_q"; the alias must be exactly this
        assert!(!candidates(1, "q_conv").iter().any(|n| n.contains("ssm1d")), "mangled conv alias");
    }
}
