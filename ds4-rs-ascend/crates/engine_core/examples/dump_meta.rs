//! Dump a GGUF's metadata keys, so the engine's config reader can learn the file's own vocabulary.
use engine_core::gguf::GgufFile;
use std::path::PathBuf;
fn main() -> anyhow::Result<()> {
    let p = std::env::args().nth(1).map(PathBuf::from).ok_or_else(|| anyhow::anyhow!("usage: dump_meta <gguf>"))?;
    let g = GgufFile::open(&p)?;
    // ROUND 537: `--all` lists every key; without it the substring allowlist below applies.
    let show_all = std::env::args().any(|a| a == "--all");
    println!("version {}  tensors {}  meta {}", g.version, g.n_tensors, g.n_meta_kv);
    // ROUND 537: SAY WHAT WAS DROPPED, ON THE LISTING ITSELF.
    //
    // The allowlist below is deliberate -- it exists so the engine's config reader can see the
    // shape keys without the tokenizer's giant arrays. The DEFECT was that it announced the
    // suppression only through the header's `meta <n>` count, and the way this tool is actually
    // used is `dump_meta <file> | grep <something>`, which strips the header.
    //
    // Round 536 cost: `grep -E '^glm5-next\.'` returned 18 keys with no context_length and no
    // U64 value anywhere, and that was half-written into a record as "llama.cpp names a key this
    // file does not contain" -- against a file that has 50 keys, one of them exactly that. What
    // caught it was a comment from round 493 quoting a key the listing also omitted, not this
    // tool. A filter that is invisible to the pipeline it is used in is a trap, so the count
    // now rides on a line that survives a grep for a key name.
    let mut shown = 0usize;
    let mut dropped: Vec<&str> = Vec::new();
    for (k, v) in &g.meta {
        let s = format!("{v:?}");
        let keep = show_all
            || k.contains("block_count") || k.contains("head") || k.contains("hidden")
            || k.contains("expert") || k.contains("vocab") || k.contains("arch")
            || k.contains("lora") || k.contains("rope") || k.contains("norm");
        if keep {
            shown += 1;
            // ROUND 539: `--all` means ALL -- truncating a value under --all hid the 46-element
            // `layer_types` array, which is the file's declarative answer to a question the
            // engine derives from tensor NAMES (and got wrong in round 458).
            let cap = if show_all { usize::MAX } else { 90 };
            println!("{k} = {}", &s[..s.len().min(cap)]);
        } else {
            dropped.push(k.as_str());
        }
    }
    if dropped.is_empty() {
        println!("KEY FILTER: none -- all {shown} of {} metadata keys listed above", g.n_meta_kv);
    } else {
        println!("KEY FILTER: listed {shown} of {} metadata keys; {} SUPPRESSED by the substring \
                  allowlist -- re-run with --all before concluding a key is absent",
                 g.n_meta_kv, dropped.len());
        println!("KEY FILTER: suppressed = {}", dropped.join(", "));
    }
    // The hybrid schedule: an MQA/MLA flag per layer. Counting it is the difference between
    // "Kimi K3 is a hybrid" and knowing HOW MANY of its 93 blocks use which attention.
    for (k, v) in &g.meta {
        if k.ends_with("head_count_kv") {
            if let engine_core::gguf::MetaValue::Array { values, .. } = v {
                let ones = values.iter().filter(|x| format!("{x:?}").contains("I32(1)")).count();
                println!("{k}: {} layers, {ones} with kv=1 (MLA), {} with kv=0 (linear/KDA)", values.len(), values.len() - ones);
            }
        }
    }
    println!("--- names containing expert/shexp in block 3 ---");
    for t in g.tensors.iter().filter(|t| t.name.starts_with("blk.4.") && (t.name.contains("exp") || t.name.contains("shexp"))) {
        println!("{}", t.name);
    }
    println!("--- every tensor of block 0 ---");
    for t in g.tensors.iter().filter(|t| t.name.starts_with("blk.4.")) {
        println!("{} {:?} {:?}", t.name, t.dims, t.ttype);
    }
    println!("--- first 24 tensor names ---");
    for t in g.tensors.iter().take(24) {
        println!("{} {:?} {:?}", t.name, t.dims, t.ttype);
    }
    Ok(())
}
