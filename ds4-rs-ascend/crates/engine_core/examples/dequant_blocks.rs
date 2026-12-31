//! Hand one real block to an independent dequantiser, and the same block's
//! values from this one, so the two can be compared byte for byte.
//!
//! usage: dequant_blocks <first-shard.gguf> <tensor-name> <out-prefix> [n-blocks]
//!
//! Writes, for the FIRST, MIDDLE and LAST block of the tensor:
//!
//!   <out-prefix>.first.raw    the stored block bytes, untouched
//!   <out-prefix>.first.f32    this engine's dequantisation of them
//!   <out-prefix>.mid.raw / .mid.f32      likewise for the middle block
//!   <out-prefix>.last.raw / .last.f32    likewise for the last block
//!
//! and prints the type and block geometry so the caller knows what to tell the
//! other implementation. Three positions rather than one because a stride or
//! offset bug shows up at one end or the other, and a middle block is where
//! neither does.
//!
//! `tools/dequant_oracle.c` reads the `.raw` files with ggml's own
//! `dequantize_row_*` and writes `.oracle.f32`; `cmp` the two `.f32` files.

use engine_core::glm5_stream::ShardedGguf;
use std::io::Write as _;
use std::path::Path;

fn dump(prefix: &str, which: &str, raw: &[u8], f32s: &[f32]) -> anyhow::Result<()> {
    let mut r = std::fs::File::create(format!("{prefix}.{which}.raw"))?;
    r.write_all(raw)?;
    let mut f = std::fs::File::create(format!("{prefix}.{which}.f32"))?;
    for v in f32s {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let shard = args.next().ok_or_else(|| {
        anyhow::anyhow!(
            "usage: dequant_blocks <first-shard.gguf> <tensor> <out-prefix> [n-blocks]"
        )
    })?;
    let name = args.next().ok_or_else(|| anyhow::anyhow!("missing tensor name"))?;
    let prefix = args.next().ok_or_else(|| anyhow::anyhow!("missing out-prefix"))?;
    // Optional: also dump a contiguous RUN of blocks from the start. Single
    // blocks at three positions cannot catch a wrong block STRIDE, because the
    // other implementation is handed exactly the bytes this one chose. A run
    // puts consecutive blocks back-to-back, which is what a stride bug breaks.
    let run: usize = match args.next() {
        Some(s) => s.parse().map_err(|_| anyhow::anyhow!("n_blocks must be an integer"))?,
        None => 0,
    };

    let g = ShardedGguf::open(Path::new(&shard))?;
    let h = g
        .handle(&name)
        .ok_or_else(|| anyhow::anyhow!("{name}: not in any shard of {shard}"))?
        .clone();
    let bytes = g.bytes_of(&name)?;
    let (bs, ts) = (h.ttype.block_size(), h.ttype.type_size());
    anyhow::ensure!(bs > 0 && ts > 0, "{name}: {ttype:?} has no block layout", ttype = h.ttype);
    anyhow::ensure!(
        bytes.len() % ts == 0,
        "{name}: {} stored bytes is not a whole number of {ts}-byte blocks",
        bytes.len()
    );
    let n_blocks = bytes.len() / ts;
    anyhow::ensure!(n_blocks >= 1, "{name}: zero blocks");

    println!("tensor      {name}");
    println!("shard       {}", h.shard);
    println!("type        {:?}  (block {bs} weights / {ts} bytes)", h.ttype);
    println!("dims        {:?}", h.dims);
    println!("blocks      {n_blocks}");

    for (which, b) in [
        ("first", 0usize),
        ("mid", n_blocks / 2),
        ("last", n_blocks - 1),
    ] {
        let raw = &bytes[b * ts..(b + 1) * ts];
        let vals = engine_core::glm5_stream::dequant_blocks(h.ttype, raw, bs)
            .map_err(|e| anyhow::anyhow!("{name}: block {b}: {e}"))?;
        dump(&prefix, which, raw, &vals)?;
        println!(
            "block {which:<5} index {b:<8} f32[0..4] {:?}",
            &vals[..4.min(vals.len())]
        );
    }

    if run > 0 {
        let take = run.min(n_blocks);
        let raw = &bytes[..take * ts];
        let vals = engine_core::glm5_stream::dequant_blocks(h.ttype, raw, take * bs)
            .map_err(|e| anyhow::anyhow!("{name}: run of {take} blocks: {e}"))?;
        dump(&prefix, "run", raw, &vals)?;
        println!("run         {take} blocks, {} weights, {} B raw", take * bs, raw.len());
    }
    Ok(())
}
