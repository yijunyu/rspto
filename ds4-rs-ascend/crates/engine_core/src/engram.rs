//! Engram n-gram memory: row layout, decode, and hashing.
//!
//! V4.1 Flash carries a hash-addressed n-gram table alongside the weights. It
//! is by far the largest thing in the file — two layers of ~384 M rows at 264
//! bytes each, ~203 GiB of a 365 GiB model — and it is never resident. A decode
//! step reads 24 rows per engram layer by index, one 264-byte row at a time.
//!
//! Row layout, from the GGUF's own `engram.encoding = "e4m3_e8m0_32_row264"`:
//! 256 E4M3 value bytes followed by 8 E8M0 scale bytes, one scale per 32
//! values. Grouped, not interleaved.
//!
//! The decode has a step that is easy to leave out and hard to see missing: a
//! scaled value is rounded to BF16 precision with round-to-nearest-even before
//! it reaches the model. Dropping that leaves every value slightly too precise,
//! which no shape or range check notices.

use anyhow::{Context, Result, bail};

/// Values per engram row.
pub const ENGRAM_DIM: usize = 256;
/// Bytes per stored row: `ENGRAM_DIM` codes + `ENGRAM_DIM / 32` scales.
pub const ENGRAM_ROW_BYTES: usize = 264;
/// Values sharing one E8M0 scale.
pub const ENGRAM_SCALE_GROUP: usize = 32;
/// Engram-carrying layers in the model.
pub const ENGRAM_LAYERS: usize = 2;
/// Tokens of history that address a row.
pub const ENGRAM_NGRAM: usize = 4;
/// Hash heads.
pub const ENGRAM_HEADS: usize = 8;
/// Rows fetched per engram layer per step.
pub const ENGRAM_COLS: usize = 24;
/// History slot holding no token yet.
pub const ENGRAM_DEAD: i32 = -1;

const _: () = assert!(ENGRAM_ROW_BYTES == ENGRAM_DIM + ENGRAM_DIM / ENGRAM_SCALE_GROUP);

/// Bytes per stored row when the table is IQ4_NL instead of e4m3+e8m0: the same
/// [`ENGRAM_DIM`] values in `block_iq4_nl` blocks of 32 (18 bytes each).
pub const ENGRAM_ROW_BYTES_IQ4_NL: usize = ENGRAM_DIM / 32 * 18;

/// A position contributes `ENGRAM_NGRAM - 1` n-grams (2-gram..4-gram), each
/// split over [`ENGRAM_HEADS`] heads, and every (n-gram size, head) pair owns
/// one bucket column. The published files state `heads_per_ngram` and
/// `ngram_size` separately, so this is the relation [`EngramLayout::from_gguf`]
/// checks them against.
const _: () = assert!((ENGRAM_NGRAM - 1) * ENGRAM_HEADS == ENGRAM_COLS);

/// One FP8-E4M3FN byte as f32, sign included.
///
/// Same grid as [`crate::attn_dispatch`]'s magnitude table, written over the
/// whole byte so the sign bit is handled in one place: for a non-zero exponent
/// the value is `(8 + mantissa) * 2^(exponent - 10)`, which is the same number
/// as `(1 + mantissa/8) * 2^(exponent - 7)`.
#[inline]
pub fn engram_e4m3(byte: u8) -> f32 {
    let exponent = ((byte >> 3) & 15) as i32;
    let mantissa = (byte & 7) as f32;
    let value = if exponent != 0 {
        (8.0 + mantissa) * exp2i(exponent - 10)
    } else {
        mantissa * exp2i(-9)
    };
    if byte & 128 != 0 { -value } else { value }
}

/// `2^n` for the small exponents this decode uses.
#[inline]
fn exp2i(n: i32) -> f32 {
    f32::from_bits((((n + 127) as u32) & 0xff) << 23)
}

/// Round `x` to BF16 precision, round-to-nearest-even, keeping f32 storage.
///
/// The engram table was produced from BF16 activations, so a decoded value that
/// keeps full f32 mantissa is not the number the model was trained against.
#[inline]
pub fn round_to_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
}

/// Decode one stored row into `ENGRAM_DIM` f32 values.
///
/// Rejects the codings the table never contains rather than letting them
/// through as NaN: code magnitude 127 is E4M3's NaN and scale 255 is E8M0's,
/// and either means the row was not written by the quantiser.
pub fn decode_engram_row(raw: &[u8], out: &mut [f32]) -> Result<()> {
    if raw.len() != ENGRAM_ROW_BYTES {
        bail!(
            "engram row is {} bytes, expected {ENGRAM_ROW_BYTES}",
            raw.len()
        );
    }
    if out.len() != ENGRAM_DIM {
        bail!("engram output is {} values, expected {ENGRAM_DIM}", out.len());
    }
    for j in 0..ENGRAM_DIM {
        let code = raw[j];
        let scale = raw[ENGRAM_DIM + j / ENGRAM_SCALE_GROUP];
        if (code & 127) == 127 || scale == 255 {
            bail!("engram row holds a NaN coding at value {j} (code {code:#04x}, scale {scale})");
        }
        let value = round_to_bf16(engram_e4m3(code) * exp2i(scale as i32 - 127));
        if !value.is_finite() {
            bail!("engram value {j} decoded to {value}");
        }
        out[j] = value;
    }
    Ok(())
}

/// Decode one IQ4_NL-encoded row into [`ENGRAM_DIM`] f32 values.
///
/// The published V4.1 GGUFs store the table as one IQ4_NL tensor rather than as
/// `e4m3_e8m0_32_row264` rows, so a row is [`ENGRAM_ROW_BYTES_IQ4_NL`] bytes.
///
/// There is NO BF16 rounding here, and that is a correction, not an omission.
/// Rounding was once applied on the reasoning that the table was produced from
/// BF16 activations -- true of the ORIGINAL container, where a value is
/// `e4m3(code) * 2^(scale-127)` and therefore carries four significant bits, so
/// rounding it to BF16's eight is a no-op (held by
/// `round_to_bf16_is_the_identity_on_the_e4m3_times_power_of_two_grid`). IQ4_NL
/// is a RE-quantisation of that table by whoever built this GGUF: its values are
/// an f16 block scale times a 4-bit grid point, which needs more than eight
/// mantissa bits, so rounding them to BF16 recovers neither the original table
/// nor what any reference computes -- it only adds error. MEASURED against
/// llama.cpp on the 1017 UD-IQ1_S build, one greedy token: with the rounding,
/// `engram_rows-1` was 0.3% off per element (sum -134.797241 against the
/// reference's -134.759430) while retrieving exactly the reference's 24 rows,
/// and that was the EARLIEST divergence anywhere in the decode.
pub fn decode_engram_row_iq4nl(raw: &[u8], out: &mut [f32]) -> Result<()> {
    if raw.len() != ENGRAM_ROW_BYTES_IQ4_NL {
        bail!(
            "engram row is {} bytes, expected {ENGRAM_ROW_BYTES_IQ4_NL} for IQ4_NL",
            raw.len()
        );
    }
    if out.len() != ENGRAM_DIM {
        bail!("engram output is {} values, expected {ENGRAM_DIM}", out.len());
    }
    let decoded = crate::glm5_stream::dequant_iq4_nl(raw);
    debug_assert_eq!(decoded.len(), ENGRAM_DIM);
    for (j, &value) in decoded.iter().enumerate() {
        if !value.is_finite() {
            bail!("engram value {j} decoded to {value}");
        }
        out[j] = value;
    }
    Ok(())
}

/// Addressing side of the engram table: the token map and the per-layer hash
/// constants that turn a token history into row indices.
#[derive(Clone, Debug)]
pub struct EngramLayout {
    /// Full vocabulary id -> compressed id. Length is the model's vocab size.
    pub token_map: Vec<u32>,
    pub compressed_vocab_size: u32,
    /// Compressed id standing in for "no token here".
    pub pad_id: u32,
    /// Table row count per layer.
    pub rows: [u32; ENGRAM_LAYERS],
    pub multipliers: [[u64; ENGRAM_NGRAM]; ENGRAM_LAYERS],
    pub primes: [[u32; ENGRAM_COLS]; ENGRAM_LAYERS],
}

/// Rolling token history, newest first. Copying it snapshots the hash state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramHistory {
    pub tail: [i32; ENGRAM_NGRAM - 1],
}

impl Default for EngramHistory {
    fn default() -> Self {
        Self { tail: [ENGRAM_DEAD; ENGRAM_NGRAM - 1] }
    }
}

impl EngramHistory {
    /// Forget the prefix. Every n-gram crossing the reset is padded.
    pub fn reset(&mut self) {
        self.tail = [ENGRAM_DEAD; ENGRAM_NGRAM - 1];
    }
}

/// Rows addressed per token: every layer's every column.
pub const ENGRAM_ROWS_PER_TOKEN: usize = ENGRAM_LAYERS * ENGRAM_COLS;

impl EngramLayout {
    /// Read the layout out of a model file's metadata.
    ///
    /// The arrays are stored flat and layer-major: `primes` is 48 entries as
    /// `[layer][col]` and `multipliers` 8 as `[layer][ngram]`. Nothing in the
    /// file labels them, so `validate` checks the one invariant that would
    /// catch a wrong split -- see there.
    pub fn from_gguf(g: &crate::gguf::GgufFile) -> Result<Self> {
        let token_map = crate::gguf::meta_u32_array(g, "deepseek41.engram.token_map")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.engram.token_map"))?;
        // TWO SPELLINGS, and the second one is what every published file uses.
        // The `engram.{rows,primes,multipliers,pad_id}` arrays below came from the
        // early `DeepSeek-V4.1-Flash-Q2.gguf`; ISTA-DASLab's GSQ-RCO builds and
        // unsloth's UD-* builds instead spell the same constants `ple.*` and store
        // the bucket offsets rather than implying them (measured 2026-11-22 off
        // each build's metadata shard). Dispatch on which set is present so a file
        // of either vintage loads, and keep `validate` as the single gate.
        if crate::gguf::meta_u32_array(g, "deepseek41.engram.rows").is_none() {
            let out = Self::from_ple_keys(g, token_map)?;
            out.validate()?;
            return Ok(out);
        }
        let rows_v = crate::gguf::meta_u32_array(g, "deepseek41.engram.rows")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.engram.rows"))?;
        let primes_v = crate::gguf::meta_u32_array(g, "deepseek41.engram.primes")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.engram.primes"))?;
        let mult_v = crate::gguf::meta_u64_array(g, "deepseek41.engram.multipliers")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.engram.multipliers"))?;
        let compressed_vocab_size =
            crate::gguf::meta_u32(g, &["deepseek41.engram.compressed_vocab_size"])
                .ok_or_else(|| anyhow::anyhow!("no engram.compressed_vocab_size"))?;
        let pad_id = crate::gguf::meta_u32(g, &["deepseek41.engram.pad_id"])
            .ok_or_else(|| anyhow::anyhow!("no engram.pad_id"))?;

        if rows_v.len() != ENGRAM_LAYERS {
            bail!("engram.rows has {} entries, expected {ENGRAM_LAYERS}", rows_v.len());
        }
        if primes_v.len() != ENGRAM_LAYERS * ENGRAM_COLS {
            bail!(
                "engram.primes has {} entries, expected {}",
                primes_v.len(),
                ENGRAM_LAYERS * ENGRAM_COLS
            );
        }
        if mult_v.len() != ENGRAM_LAYERS * ENGRAM_NGRAM {
            bail!(
                "engram.multipliers has {} entries, expected {}",
                mult_v.len(),
                ENGRAM_LAYERS * ENGRAM_NGRAM
            );
        }

        let mut primes = [[0u32; ENGRAM_COLS]; ENGRAM_LAYERS];
        let mut multipliers = [[0u64; ENGRAM_NGRAM]; ENGRAM_LAYERS];
        for l in 0..ENGRAM_LAYERS {
            primes[l].copy_from_slice(&primes_v[l * ENGRAM_COLS..(l + 1) * ENGRAM_COLS]);
            multipliers[l].copy_from_slice(&mult_v[l * ENGRAM_NGRAM..(l + 1) * ENGRAM_NGRAM]);
        }
        let out = Self {
            token_map,
            compressed_vocab_size,
            pad_id,
            rows: [rows_v[0], rows_v[1]],
            multipliers,
            primes,
        };
        out.validate()?;
        Ok(out)
    }


    /// The `ple.*` spelling, from a file that states the bucket layout as flat
    /// 48-entry arrays over (layer, n-gram size, head) plus running offsets.
    ///
    /// Three things differ from the `engram.*` spelling and each one is a chance
    /// to read a plausible wrong number:
    ///
    /// 1. `head_vocab_sizes` ARE the per-column primes, and `head_offsets` their
    ///    running sum across the whole table — layer 1's offsets continue from
    ///    layer 0's rather than restarting. Checking each offset against the
    ///    running sum pins the layer-major split independently of `validate`'s
    ///    prime-sum invariant: a transposed read breaks it at the first column.
    /// 2. `pad_token_id` is a RAW token id where this struct's `pad_id` is a
    ///    COMPRESSED one — the reference implementation reads
    ///    `token_map[engram_pad_id]` (DeepSeek's `inference/engram.py`,
    ///    `NgramHashState.__init__`). They coincide at 2 for V4.1, which is
    ///    exactly why mapping it has to be deliberate.
    /// 3. `compressed_vocab_size` is present in unsloth's build and absent in
    ///    ISTA-DASLab's. Where absent it is derived from the map, whose compressed
    ///    ids are handed out densely from 0 by construction, so `max + 1` is the
    ///    size — and `validate` then rejects any id the derivation missed.
    ///
    /// The table is ONE tensor here, not one per layer: a reader serving layer
    /// `l` must start at row `sum(rows[..l])`, because `hash` returns indices
    /// relative to the layer's own band.
    fn from_ple_keys(g: &crate::gguf::GgufFile, token_map: Vec<u32>) -> Result<Self> {
        let layers = crate::gguf::meta_u32_array(g, "deepseek41.ple.layers")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.ple.layers"))?;
        if layers.len() != ENGRAM_LAYERS {
            bail!("ple.layers names {} layers, expected {ENGRAM_LAYERS}", layers.len());
        }
        let ngram = crate::gguf::meta_u32(g, &["deepseek41.ple.ngram_size"])
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.ple.ngram_size"))?;
        if ngram as usize != ENGRAM_NGRAM {
            bail!("ple.ngram_size is {ngram}, expected {ENGRAM_NGRAM}");
        }
        let heads = crate::gguf::meta_u32(g, &["deepseek41.ple.heads_per_ngram"])
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.ple.heads_per_ngram"))?;
        if heads as usize != ENGRAM_HEADS {
            bail!("ple.heads_per_ngram is {heads}, expected {ENGRAM_HEADS}");
        }
        // U64 in the file, not U32: `head_offsets` runs to 752 021 961 on the real
        // build and the writer sized both arrays to hold it. `meta_u32_array`
        // refuses U64 elements rather than truncating them, so read them wide and
        // range-check below -- measured against unsloth's metadata shard, where
        // reading them as U32 made the whole layout look absent.
        let primes_v = crate::gguf::meta_u64_array(g, "deepseek41.ple.head_vocab_sizes")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.ple.head_vocab_sizes"))?;
        let offsets_v = crate::gguf::meta_u64_array(g, "deepseek41.ple.head_offsets")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.ple.head_offsets"))?;
        let mult_v = crate::gguf::meta_u64_array(g, "deepseek41.ple.layer_multipliers")
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.ple.layer_multipliers"))?;
        let want_cols = ENGRAM_LAYERS * ENGRAM_COLS;
        if primes_v.len() != want_cols {
            bail!("ple.head_vocab_sizes has {} entries, expected {want_cols}", primes_v.len());
        }
        if offsets_v.len() != want_cols {
            bail!("ple.head_offsets has {} entries, expected {want_cols}", offsets_v.len());
        }
        if mult_v.len() != ENGRAM_LAYERS * ENGRAM_NGRAM {
            bail!(
                "ple.layer_multipliers has {} entries, expected {}",
                mult_v.len(),
                ENGRAM_LAYERS * ENGRAM_NGRAM
            );
        }

        let pad_token = crate::gguf::meta_u32(g, &["deepseek41.engram.pad_token_id"])
            .ok_or_else(|| anyhow::anyhow!("no deepseek41.engram.pad_token_id"))?;
        let pad_id = *token_map.get(pad_token as usize).ok_or_else(|| {
            anyhow::anyhow!(
                "engram.pad_token_id {pad_token} is outside a token_map of {}",
                token_map.len()
            )
        })?;
        let compressed_vocab_size =
            match crate::gguf::meta_u32(g, &["deepseek41.engram.compressed_vocab_size"]) {
                Some(v) => v,
                None => token_map.iter().copied().max().map(|m| m + 1).unwrap_or(0),
            };

        let mut primes = [[0u32; ENGRAM_COLS]; ENGRAM_LAYERS];
        let mut multipliers = [[0u64; ENGRAM_NGRAM]; ENGRAM_LAYERS];
        let mut rows = [0u32; ENGRAM_LAYERS];
        let mut running: u64 = 0;
        for l in 0..ENGRAM_LAYERS {
            let mut layer_rows: u64 = 0;
            for c in 0..ENGRAM_COLS {
                let i = l * ENGRAM_COLS + c;
                if offsets_v[i] != running {
                    bail!(
                        "ple.head_offsets[{i}] is {} but the primes before it sum to {running}; \
                         the flat arrays are not (layer, n-gram, head)-major",
                        offsets_v[i]
                    );
                }
                if primes_v[i] > u32::MAX as u64 {
                    bail!("ple.head_vocab_sizes[{i}] is {}, past a u32 modulus", primes_v[i]);
                }
                primes[l][c] = primes_v[i] as u32;
                running += primes_v[i];
                layer_rows += primes_v[i];
            }
            if layer_rows > u32::MAX as u64 {
                bail!("engram layer {l} needs {layer_rows} rows, past a u32 index");
            }
            rows[l] = layer_rows as u32;
            multipliers[l].copy_from_slice(&mult_v[l * ENGRAM_NGRAM..(l + 1) * ENGRAM_NGRAM]);
        }

        Ok(Self { token_map, compressed_vocab_size, pad_id, rows, multipliers, primes })
    }

    /// Check the layout is self-consistent.
    ///
    /// The load-bearing one is `sum(primes[layer]) == rows[layer]`: each column
    /// owns a disjoint prime-sized band of the table and the bands tile it
    /// exactly. That makes it a real check on the flat arrays' layer-major
    /// split -- a transposed read fails it -- and it also proves every row index
    /// this layout can produce is in range, which is why hashing afterwards
    /// needs no bounds test.
    ///
    /// Multipliers must be odd (an even multiplier loses the low bit of every
    /// id) and small enough that `id * multiplier` cannot overflow into the
    /// sign bit.
    pub fn validate(&self) -> Result<()> {
        if self.token_map.is_empty() {
            bail!("engram token_map is empty");
        }
        if self.compressed_vocab_size == 0 || self.compressed_vocab_size > i32::MAX as u32 {
            bail!("engram compressed_vocab_size {} out of range", self.compressed_vocab_size);
        }
        if self.pad_id >= self.compressed_vocab_size {
            bail!("engram pad_id {} >= compressed vocab {}", self.pad_id, self.compressed_vocab_size);
        }
        for (tok, &c) in self.token_map.iter().enumerate() {
            if c >= self.compressed_vocab_size {
                bail!("token_map[{tok}] = {c} >= compressed vocab {}", self.compressed_vocab_size);
            }
        }
        for l in 0..ENGRAM_LAYERS {
            for (j, &m) in self.multipliers[l].iter().enumerate() {
                if m & 1 == 0 {
                    bail!("engram multiplier[{l}][{j}] = {m} is even");
                }
                if m > i64::MAX as u64 / self.compressed_vocab_size as u64 {
                    bail!("engram multiplier[{l}][{j}] = {m} can overflow");
                }
            }
            let mut total: u64 = 0;
            for (c, &prime) in self.primes[l].iter().enumerate() {
                if prime < 2 {
                    bail!("engram prime[{l}][{c}] = {prime} < 2");
                }
                total += prime as u64;
            }
            if total != self.rows[l] as u64 {
                bail!(
                    "engram layer {l}: primes sum to {total} but the table has {} rows",
                    self.rows[l]
                );
            }
        }
        Ok(())
    }

    /// Row indices for `tokens`, advancing `history`.
    ///
    /// Output is `[token][layer][column]`, `ENGRAM_ROWS_PER_TOKEN` per token,
    /// and INCLUDES masked positions -- the caller suppresses engram there
    /// rather than this producing a short result, so the stride stays fixed.
    ///
    /// `mask`, when given, is one byte per token; zero means the position is
    /// masked out and contributes no token to the history.
    pub fn hash(
        &self,
        history: &mut EngramHistory,
        tokens: &[i32],
        mask: Option<&[u8]>,
        rows: &mut [u32],
    ) -> Result<()> {
        if let Some(m) = mask {
            if m.len() != tokens.len() {
                bail!("engram mask is {} bytes for {} tokens", m.len(), tokens.len());
            }
        }
        let want = tokens.len() * ENGRAM_ROWS_PER_TOKEN;
        if rows.len() != want {
            bail!("engram row buffer is {} entries, expected {want}", rows.len());
        }
        for &t in &history.tail {
            if t < ENGRAM_DEAD || (t >= 0 && t as u32 >= self.compressed_vocab_size) {
                bail!("engram history holds {t}, outside the compressed vocab");
            }
        }
        for (i, &t) in tokens.iter().enumerate() {
            if t < 0 || t as usize >= self.token_map.len() {
                bail!("token {i} = {t} is outside the vocabulary");
            }
        }

        let mut w = 0usize;
        for (i, &tok) in tokens.iter().enumerate() {
            let current = if mask.is_some_and(|m| m[i] == 0) {
                ENGRAM_DEAD
            } else {
                self.token_map[tok as usize] as i32
            };

            // Build the n-gram newest-first. `blocked` is STICKY: once a dead
            // slot is reached everything older is padded too, so a prefix that
            // has not filled up yet cannot alias a real n-gram by reusing
            // whatever happens to sit in the older slots.
            let mut ids = [0u32; ENGRAM_NGRAM];
            let mut blocked = false;
            for j in 0..ENGRAM_NGRAM {
                let id = if j == 0 { current } else { history.tail[j - 1] };
                blocked |= id == ENGRAM_DEAD;
                ids[j] = if blocked { self.pad_id } else { id as u32 };
            }

            for l in 0..ENGRAM_LAYERS {
                let mut hash = (ids[0] as u64).wrapping_mul(self.multipliers[l][0]);
                let mut offset: u32 = 0;
                for j in 1..ENGRAM_NGRAM {
                    hash ^= (ids[j] as u64).wrapping_mul(self.multipliers[l][j]);
                    // Every head in this step shares the one hash; they differ
                    // only by modulus and by which band of the table they
                    // address.
                    for head in 0..ENGRAM_HEADS {
                        let col = (j - 1) * ENGRAM_HEADS + head;
                        let prime = self.primes[l][col];
                        rows[w] = (hash % prime as u64) as u32 + offset;
                        w += 1;
                        offset += prime;
                    }
                }
            }

            for j in (1..ENGRAM_NGRAM - 1).rev() {
                history.tail[j] = history.tail[j - 1];
            }
            history.tail[0] = current;
        }
        debug_assert_eq!(w, want);
        Ok(())
    }
}


/// An open engram table: one file descriptor dedicated to row reads.
///
/// **Deliberately NOT an mmap and not the model's Metal view.** The table is
/// ~101 GiB per layer and every read is a cold random row, so letting it through
/// the page cache would evict resident weights to cache bytes that are never
/// read twice. On macOS the descriptor is opened with `F_NOCACHE` and
/// `F_RDAHEAD(0)` for exactly that reason -- and it is also why a throughput
/// number measured on this path must come from a cold fd, since a cached read
/// reports the cache's bandwidth and not the device's.
pub struct EngramTable {
    file: std::fs::File,
    offset: u64,
    rows: u32,
    enc: EngramEncoding,
}

/// How a table's rows are stored. Both hold [`ENGRAM_DIM`] values per row and
/// differ only in the container, so the table reader is one piece of code.
///
/// `E4m3Row264` is the file's own `engram.encoding = "e4m3_e8m0_32_row264"`.
/// `Iq4Nl` is what the published V4.1 GGUFs use for the combined
/// `per_layer_token_embd` tensor (measured 2026-11-22).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramEncoding {
    E4m3Row264,
    Iq4Nl,
}

impl EngramEncoding {
    /// Stored bytes per row.
    pub fn row_bytes(self) -> usize {
        match self {
            Self::E4m3Row264 => ENGRAM_ROW_BYTES,
            Self::Iq4Nl => ENGRAM_ROW_BYTES_IQ4_NL,
        }
    }

    /// The GGUF type that carries this encoding, for picking one off a tensor.
    pub fn from_ggml(ttype: crate::gguf::GgmlType) -> Result<Self> {
        match ttype {
            crate::gguf::GgmlType::I8 => Ok(Self::E4m3Row264),
            crate::gguf::GgmlType::IQ4_NL => Ok(Self::Iq4Nl),
            other => bail!("engram table type {other:?} is neither I8 rows nor IQ4_NL"),
        }
    }

    fn decode(self, raw: &[u8], out: &mut [f32]) -> Result<()> {
        match self {
            Self::E4m3Row264 => decode_engram_row(raw, out),
            Self::Iq4Nl => decode_engram_row_iq4nl(raw, out),
        }
    }
}

impl EngramTable {
    /// Open `path` as a table of `rows` rows beginning at `offset`.
    ///
    /// Checks the extent lies inside the file, so a row index validated against
    /// `rows` can never read past the end.
    pub fn open(path: &std::path::Path, offset: u64, rows: u32) -> Result<Self> {
        Self::open_encoded(path, offset, rows, EngramEncoding::E4m3Row264)
    }

    /// As [`Self::open`], for a table stored in `enc`.
    pub fn open_encoded(
        path: &std::path::Path,
        offset: u64,
        rows: u32,
        enc: EngramEncoding,
    ) -> Result<Self> {
        if rows == 0 {
            bail!("engram table has no rows");
        }
        let bytes = rows as u64 * enc.row_bytes() as u64;
        if offset > i64::MAX as u64 || bytes > i64::MAX as u64 - offset {
            bail!("engram table extent {offset}+{bytes} is not addressable");
        }
        let file = std::fs::File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() {
            bail!("engram table {} is not a regular file", path.display());
        }
        if offset + bytes > meta.len() {
            bail!(
                "engram table wants {} bytes at {offset} but {} is {} bytes",
                bytes,
                path.display(),
                meta.len()
            );
        }
        let t = Self { file, offset, rows, enc };
        t.set_uncached()?;
        Ok(t)
    }

    /// Take the descriptor out of the page cache and turn read-ahead off.
    ///
    /// Read-ahead is worse than useless here: rows are hashed, so the bytes
    /// after one row are not the next row wanted.
    #[cfg(target_os = "macos")]
    fn set_uncached(&self) -> Result<()> {
        use std::os::unix::io::AsRawFd;
        let fd = self.file.as_raw_fd();
        // SAFETY: fd is owned by self.file and both commands take an int arg.
        unsafe {
            if libc::fcntl(fd, libc::F_NOCACHE, 1) != 0 {
                bail!("F_NOCACHE on the engram table: {}", std::io::Error::last_os_error());
            }
            if libc::fcntl(fd, libc::F_RDAHEAD, 0) != 0 {
                bail!("F_RDAHEAD on the engram table: {}", std::io::Error::last_os_error());
            }
        }
        Ok(())
    }

    #[cfg(not(target_os = "macos"))]
    fn set_uncached(&self) -> Result<()> {
        // POSIX has no per-descriptor equivalent; posix_fadvise(RANDOM) is the
        // closest and is advisory. Left to the caller's io scheduler.
        Ok(())
    }

    /// Rows in the table.
    pub fn rows(&self) -> u32 {
        self.rows
    }

    /// Read one row's raw bytes, retrying short and interrupted reads.
    pub fn read_row_raw(&self, row: u32, into: &mut [u8]) -> Result<()> {
        if row >= self.rows {
            bail!("engram row {row} is past the table's {} rows", self.rows);
        }
        let row_bytes = self.enc.row_bytes();
        if into.len() != row_bytes {
            bail!("engram row buffer is {} bytes, expected {row_bytes}", into.len());
        }
        use std::os::unix::fs::FileExt;
        let base = self.offset + row as u64 * row_bytes as u64;
        let mut done = 0usize;
        while done < row_bytes {
            match self.file.read_at(&mut into[done..], base + done as u64) {
                Ok(0) => bail!("engram row {row} hit EOF after {done} bytes"),
                Ok(n) => done += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }

    /// Read and decode one row into `ENGRAM_DIM` f32 values.
    pub fn read_row(&self, row: u32, out: &mut [f32]) -> Result<()> {
        // One row of stack space either way: ENGRAM_ROW_BYTES is the larger
        // encoding, and the slice handed down is exactly this table's row.
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        let raw = &mut raw[..self.enc.row_bytes()];
        self.read_row_raw(row, raw)?;
        self.enc.decode(raw, out)
    }

    /// The encoding this table's rows are stored in.
    pub fn encoding(&self) -> EngramEncoding {
        self.enc
    }

    /// Read and decode `rows` in order into `out`, which is `[row][ENGRAM_DIM]`.
    ///
    /// Temporary storage is one row, independent of how many rows are asked
    /// for -- the table must never be staged whole.
    pub fn read_rows(&self, rows: &[u32], out: &mut [f32]) -> Result<()> {
        let want = rows.len() * ENGRAM_DIM;
        if out.len() != want {
            bail!("engram output is {} values, expected {want}", out.len());
        }
        // Validate every index first, so a bad request writes nothing.
        for (i, &r) in rows.iter().enumerate() {
            if r >= self.rows {
                bail!("engram row request {i} = {r} is past the table's {} rows", self.rows);
            }
        }
        let mut buf = [0u8; ENGRAM_ROW_BYTES];
        let raw = &mut buf[..self.enc.row_bytes()];
        for (i, &r) in rows.iter().enumerate() {
            self.read_row_raw(r, raw)?;
            self.enc.decode(raw, &mut out[i * ENGRAM_DIM..(i + 1) * ENGRAM_DIM])?;
        }
        Ok(())
    }
}

/// The engram gate: how an n-gram lookup enters the residual stream.
///
/// Reference: DeepSeek V4.1 Flash inference/model.py, class Engram (read from
/// the released /data0/DeepSeek-V4.1-Flash/inference on the 910b host,
/// 2026-11-23). The rows this gate consumes come from EngramTable above; this
/// is the step that turns them into a residual-stream update, and without it a
/// V4.1 decode is missing a model component rather than merely slower.
///
/// The published GGUFs carry the two weights per engram layer as:
///   blk.N.engram_kv.weight   [6144, 25600] Q6_K  -- rows x (key || value)
///   blk.N.engram_gate.weight [5120, 4]     F32   -- q_weight * k_weight
/// 6144 = ENGRAM_COLS * ENGRAM_DIM is the flattened lookup; 25600 =
/// d_model * (hc_mult + 1) is hc_mult keys followed by one shared value.
/// The reference keeps q_weight and k_weight separate but only ever uses their
/// product, which is why one tensor suffices here.
pub struct EngramGate {
    /// Residual width (5120 on V4.1 Flash).
    pub d_model: usize,
    /// Hyper-Connection copies of the stream (hc_mult = 4 on V4.1 Flash).
    pub hc_mult: usize,
    /// RMS epsilon, deepseek41.attention.layer_norm_rms_epsilon (1e-20).
    pub eps: f32,
    /// Row-major by output: [d_model * (hc_mult + 1)][ENGRAM_COLS * ENGRAM_DIM],
    /// the layout crate::forward::matvec_f32 expects and the order GGUF stores
    /// (ne0 = input is contiguous).
    kv: Vec<f32>,
    /// [hc_mult][d_model].
    gate: Vec<f32>,
}

impl EngramGate {
    /// Dequantize the two tensors as the file stores them and check their
    /// shapes against d_model and hc_mult, so a mis-shaped layer is refused
    /// here rather than producing a plausible wrong update.
    pub fn from_raw(
        kv_raw: &[u8], kv_ttype: crate::gguf::GgmlType, gate_raw: &[u8],
        gate_ttype: crate::gguf::GgmlType, d_model: usize, hc_mult: usize, eps: f32,
    ) -> Result<Self> {
        if d_model == 0 || hc_mult == 0 {
            bail!("engram gate needs a non-zero d_model and hc_mult, got {d_model} and {hc_mult}");
        }
        let d_in = ENGRAM_COLS * ENGRAM_DIM;
        let d_out = d_model * (hc_mult + 1);
        let kv = crate::glm5_stream::dequant_blocks(kv_ttype, kv_raw, d_out * d_in)
            .with_context(|| format!("dequantizing the engram kv projection ({kv_ttype:?})"))?;
        let gate = crate::glm5_stream::dequant_blocks(gate_ttype, gate_raw, hc_mult * d_model)
            .with_context(|| format!("dequantizing the engram gate weight ({gate_ttype:?})"))?;
        Self::new(d_model, hc_mult, eps, kv, gate)
    }

    /// Same checks, for weights already in f32.
    pub fn new(
        d_model: usize, hc_mult: usize, eps: f32, kv: Vec<f32>, gate: Vec<f32>,
    ) -> Result<Self> {
        let d_in = ENGRAM_COLS * ENGRAM_DIM;
        let d_out = d_model * (hc_mult + 1);
        if kv.len() != d_out * d_in {
            bail!(
                "engram kv projection is {} values, expected {d_out} x {d_in}",
                kv.len()
            );
        }
        if gate.len() != hc_mult * d_model {
            bail!(
                "engram gate weight is {} values, expected {hc_mult} x {d_model}",
                gate.len()
            );
        }
        if !(eps > 0.0) {
            bail!("engram gate needs a positive rms epsilon, got {eps}");
        }
        Ok(Self { d_model, hc_mult, eps, kv, gate })
    }

    /// Write the lookup into the stream, in place.
    ///
    /// h is [hc_mult][d_model], the Hyper-Connection copies of the residual
    /// stream as the block sees them; rows is [ENGRAM_COLS][ENGRAM_DIM], the
    /// decoded table rows for this token and this engram layer, in column
    /// order (the order EngramLayout::hash emits).
    ///
    /// Per copy c the update is
    ///   rstd = rsqrt(mean(h_c^2) + eps) * rsqrt(mean(key_c^2) + eps)
    ///   dot  = sum(h_c * gate_c * key_c) * rstd / sqrt(d_model)
    ///   g    = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))
    ///   h_c += g * value
    /// The normalisation is per (token, copy) over d_model and NOT joint over
    /// the copies; the signed square root before the sigmoid is what the
    /// training kernel does, and the clamp keeps the derivative finite at zero.
    /// The value is shared: one vector added to every copy, each with its own
    /// gate.
    /// `stack_layer` is the index of the block this engram belongs to (1 or 14
    /// on the published build). It is carried only so the oracle taps can use
    /// the names the reference graph gives these nodes (`engram_rows-L`,
    /// `engram_kv-L`, `engram_dot-L`, `engram_gate-L`), which is what makes a
    /// per-rung comparison against llama.cpp possible.
    pub fn apply(&self, h: &mut [f32], rows: &[f32], stack_layer: usize) -> Result<()> {
        let (d, hc) = (self.d_model, self.hc_mult);
        if h.len() != hc * d {
            bail!("engram stream is {} values, expected {hc} x {d}", h.len());
        }
        if rows.len() != ENGRAM_COLS * ENGRAM_DIM {
            bail!(
                "engram lookup is {} values, expected {} x {ENGRAM_DIM}",
                rows.len(),
                ENGRAM_COLS
            );
        }
        crate::decode_step::oracle_tap(&format!("engram_rows-{stack_layer}"), rows);
        // Offline-probe hook: dump the exact f32 arrays this rung consumes, so
        // ggml's OWN to_float / from_float / vec_dot can be run on them and each
        // stage compared separately. ggml never dequantises during a decode -- it
        // does an integer dot -- so a dequant a few ULP off is invisible except in
        // a dot whose terms cancel, which is exactly this rung (round 239).
        if let Ok(prefix) = std::env::var("DS4_DUMP_ENGRAM_BIN") {
            dump_engram_probe(&prefix, stack_layer, rows, &self.kv);
        }
        // `blk.N.engram_kv.weight` is Q6_K, so ggml quantises THIS activation to
        // Q8_K before the integer dot -- 6144 = 24 x 256, i.e. one super-block
        // per engram row. Round 236 wired the gate through nine decode sites and
        // missed this one, which is the only quantised matvec inside an engram
        // layer and so the only one at blocks 1 and 14 left dotting an unrounded
        // activation.
        let rows_owned;
        let rows_in: &[f32] = if crate::forward::ggml_act_q8k_on() {
            rows_owned = crate::forward::act_round_trip(rows);
            &rows_owned
        } else {
            rows
        };
        let kv = crate::forward::matvec_f32(&self.kv, rows_in, d * (hc + 1));
        crate::decode_step::oracle_tap(&format!("engram_kv-{stack_layer}"), &kv);
        let (key, value) = kv.split_at(hc * d);
        let scale = (d as f32).sqrt().recip();
        // Collected for the taps below: the reference prints the pre-sigmoid
        // dot and the gate as `engram_dot-L` and `engram_gate-L`, both {1, hc}.
        let mut dots = Vec::with_capacity(hc);
        let mut gates = Vec::with_capacity(hc);
        for c in 0..hc {
            let hc_slice = &h[c * d..(c + 1) * d];
            let key_c = &key[c * d..(c + 1) * d];
            let gate_c = &self.gate[c * d..(c + 1) * d];
            let mean_sq = |v: &[f32]| v.iter().map(|&x| x * x).sum::<f32>() / d as f32;
            let rstd = (mean_sq(hc_slice) + self.eps).sqrt().recip()
                * (mean_sq(key_c) + self.eps).sqrt().recip();
            let dot: f32 = hc_slice
                .iter()
                .zip(gate_c.iter())
                .zip(key_c.iter())
                .map(|((&hv, &gv), &kvv)| hv * gv * kvv)
                .sum::<f32>()
                * rstd
                * scale;
            let g = sigmoid(dot.abs().max(ENGRAM_GATE_CLAMP).sqrt().copysign(dot));
            dots.push(dot);
            gates.push(g);
            for (hv, &vv) in h[c * d..(c + 1) * d].iter_mut().zip(value.iter()) {
                *hv += g * vv;
            }
        }
        crate::decode_step::oracle_tap(&format!("engram_dot-{stack_layer}"), &dots);
        crate::decode_step::oracle_tap(&format!("engram_gate-{stack_layer}"), &gates);
        Ok(())
    }
}

/// Write what an offline comparison against ggml needs: the engram rows a layer
/// consumed, and the first [`PROBE_OUT_ROWS`] OUTPUT rows of the dequantised kv
/// projection (the whole projection is 629 MB, and three rows answer the
/// question). Little-endian f32, no header -- the reader knows the lengths.
///
/// Paths are `<prefix>rows-<layer>.bin` and `<prefix>wdq-<layer>.bin`. A failure
/// to write is reported and ignored: this is an instrument, and losing it must
/// not change a decode.
fn dump_engram_probe(prefix: &str, layer: usize, rows: &[f32], kv: &[f32]) {
    const PROBE_OUT_ROWS: usize = 3;
    let d_in = ENGRAM_COLS * ENGRAM_DIM;
    let take = (PROBE_OUT_ROWS * d_in).min(kv.len());
    for (name, values) in [("rows", rows), ("wdq", &kv[..take])] {
        let path = format!("{prefix}{name}-{layer}.bin");
        // Keep the FIRST call's data. The probe compares against POSITION 0, and
        // a decode that generates a token calls this again at position 1, whose
        // rows are different -- overwriting them silently cost round 239 a run.
        if std::path::Path::new(&path).exists() {
            continue;
        }
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        if let Err(e) = std::fs::write(&path, &bytes) {
            eprintln!("ENGRAM_PROBE could not write {path}: {e}");
        } else {
            eprintln!("ENGRAM_PROBE wrote {path} ({} f32)", values.len());
        }
    }
}

/// Lower bound on |dot| before the square root, from the reference
/// (Engram.clamp_value). Without it the gradient at dot = 0 is unbounded, and
/// inference inherits the clamp so that a zero stream gives sigmoid(1e-3)
/// rather than sigmoid(0).
pub const ENGRAM_GATE_CLAMP: f32 = 1e-6;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
/// Everything a decode step needs to add the n-gram component for one token:
/// the addressing ([EngramLayout]), the rows ([EngramTable], one descriptor per
/// engram layer's band of the table) and the per-layer gate that writes a
/// lookup into the stream ([EngramGate]).
///
/// [EngramRuntime::open] is the only way to build one from a model file, and it
/// REFUSES a file whose engram tensors it cannot read rather than handing back a
/// runtime that contributes nothing. A decode missing this component is a
/// SMALLER model than the checkpoint describes, so a throughput number taken
/// from it would not be comparable with a baseline that runs the whole one.
///
/// Cost: open dequantizes every engram_kv projection to f32, which is
/// 6144 x 25600 x 4 B = 629 MB per engram layer (1.26 GB on V4.1 Flash). The
/// tables are NOT loaded -- they stay on disk and are read one row at a time,
/// for the reason [EngramTable] documents.
pub struct EngramRuntime {
    pub layout: EngramLayout,
    /// Stack layer index per engram, in layer_hash_index order (blocks 1 and 14
    /// on the published V4.1 Flash build).
    pub layer_ids: Vec<usize>,
    /// One descriptor per engram layer. The published build keeps both layers
    /// in ONE combined per_layer_token_embd.weight tensor, so band l starts
    /// sum(rows[..l]) rows in; EngramLayout::hash emits BAND-LOCAL indices (its
    /// running offset restarts at 0 for every layer), which is what these want.
    tables: Vec<EngramTable>,
    gates: Vec<EngramGate>,
}

impl std::fmt::Debug for EngramRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramRuntime")
            .field("layer_ids", &self.layer_ids)
            .field("rows", &self.layout.rows)
            .field("d_model", &self.gates.first().map(|g| g.d_model))
            .field("hc_mult", &self.gates.first().map(|g| g.hc_mult))
            .finish()
    }
}

/// The block index of a per-block tensor, when the name is exactly
/// blk.N.<role>.weight. Nothing else matches: a longer role that merely starts
/// with the same letters must not be read as that role.
fn block_tensor_index(name: &str, role: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (idx, tail) = rest.split_once('.')?;
    if tail != format!("{role}.weight") {
        return None;
    }
    idx.parse().ok()
}

/// Copy one tensor's bytes out of a shard.
fn read_tensor_span(path: &std::path::Path, start: usize, len: usize) -> Result<Vec<u8>> {
    let map = crate::layer_view::MmapSource::open(path)
        .with_context(|| format!("mapping {}", path.display()))?;
    let bytes = map.as_slice();
    let end = start.checked_add(len).context("tensor span overflows")?;
    if end > bytes.len() {
        bail!(
            "tensor span {start}..{end} is past the end of {} ({} bytes)",
            path.display(),
            bytes.len()
        );
    }
    Ok(bytes[start..end].to_vec())
}

impl EngramRuntime {
    /// Open the n-gram memory of the model at `path`, following a split file
    /// into whichever shard holds each tensor.
    ///
    /// Ok(None) means the build carries NO engram tensors at all (V4 Flash):
    /// that model has no n-gram component to miss. Err means it carries them
    /// and they could not be read, which is a refusal, not a fallback.
    pub fn open(
        path: &std::path::Path, d_model: usize, hc_mult: usize, eps: f32,
    ) -> Result<Option<Self>> {
        use std::collections::BTreeMap;
        type Span = (std::path::PathBuf, usize, usize, crate::gguf::GgmlType);
        type TableAt = (std::path::PathBuf, u64, crate::gguf::GgmlType);
        let shards = crate::glm5_stream::discover_shards_pub(path)?;
        let mut kv: BTreeMap<usize, Span> = BTreeMap::new();
        let mut gate: BTreeMap<usize, Span> = BTreeMap::new();
        // Two shapes in the wild: one combined table for both layers, or one
        // blk.N.engram_embd.weight per engram layer.
        let mut combined: Option<TableAt> = None;
        let mut per_layer: BTreeMap<usize, TableAt> = BTreeMap::new();
        for sp in &shards {
            let sg = crate::gguf::GgufFile::open(sp)
                .with_context(|| format!("opening shard {}", sp.display()))?;
            for t in &sg.tensors {
                let start = (sg.tensor_data_offset + t.offset) as usize;
                let len = sg.tensor_byte_size(t) as usize;
                if let Some(i) = block_tensor_index(&t.name, "engram_kv") {
                    kv.insert(i, (sp.clone(), start, len, t.ttype));
                } else if let Some(i) = block_tensor_index(&t.name, "engram_gate") {
                    gate.insert(i, (sp.clone(), start, len, t.ttype));
                } else if let Some(i) = block_tensor_index(&t.name, "engram_embd") {
                    per_layer.insert(i, (sp.clone(), start as u64, t.ttype));
                } else if t.name == "per_layer_token_embd.weight" {
                    combined = Some((sp.clone(), start as u64, t.ttype));
                }
            }
        }
        if kv.is_empty() && gate.is_empty() && combined.is_none() && per_layer.is_empty() {
            return Ok(None);
        }

        let g = crate::gguf::GgufFile::open(path)?;
        let layout = EngramLayout::from_gguf(&g)
            .context("this model carries engram tensors but no readable engram layout")?;
        layout.validate()?;

        let layer_ids: Vec<usize> = kv.keys().copied().collect();
        if layer_ids.len() != ENGRAM_LAYERS {
            bail!(
                "found {} engram_kv tensors ({layer_ids:?}), expected {ENGRAM_LAYERS}",
                layer_ids.len()
            );
        }
        let gate_ids: Vec<usize> = gate.keys().copied().collect();
        if gate_ids != layer_ids {
            bail!("engram_gate blocks {gate_ids:?} do not match engram_kv blocks {layer_ids:?}");
        }

        let mut tables = Vec::with_capacity(ENGRAM_LAYERS);
        if let Some((tp, off, ttype)) = combined {
            let enc = EngramEncoding::from_ggml(ttype)?;
            let mut band = 0u64;
            for l in 0..ENGRAM_LAYERS {
                tables.push(
                    EngramTable::open_encoded(
                        &tp,
                        off + band * enc.row_bytes() as u64,
                        layout.rows[l],
                        enc,
                    )
                    .with_context(|| format!("opening engram table band {l}"))?,
                );
                band += layout.rows[l] as u64;
            }
        } else {
            for (l, id) in layer_ids.iter().enumerate() {
                let (tp, off, ttype) = per_layer.get(id).ok_or_else(|| {
                    anyhow::anyhow!("block {id} has an engram gate but no engram_embd table")
                })?;
                let enc = EngramEncoding::from_ggml(*ttype)?;
                tables.push(
                    EngramTable::open_encoded(tp, *off, layout.rows[l], enc)
                        .with_context(|| format!("opening the engram table of block {id}"))?,
                );
            }
        }

        let mut gates = Vec::with_capacity(ENGRAM_LAYERS);
        for id in &layer_ids {
            let (kp, ks, kl, kt) = &kv[id];
            let (gp, gs, gl, gt) = &gate[id];
            let kv_raw = read_tensor_span(kp, *ks, *kl)?;
            let gate_raw = read_tensor_span(gp, *gs, *gl)?;
            gates.push(
                EngramGate::from_raw(&kv_raw, *kt, &gate_raw, *gt, d_model, hc_mult, eps)
                    .with_context(|| format!("building the engram gate of block {id}"))?,
            );
        }

        Ok(Some(Self { layout, layer_ids, tables, gates }))
    }

    /// How many engram layers this runtime carries.
    pub fn layers(&self) -> usize {
        self.tables.len()
    }

    /// The decoded table rows for one token: one Vec per engram layer, in
    /// layer_hash_index order.
    ///
    /// Hashes ONCE for every engram layer and advances the history exactly
    /// once, which is what the reference does (its engram_hashes is computed
    /// before the stack and indexed per layer). Hashing per layer instead would
    /// consume the history twice per token and address the wrong rows.
    pub fn lookup(&self, history: &mut EngramHistory, token: i32) -> Result<Vec<Vec<f32>>> {
        let mut idx = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        self.layout.hash(history, &[token], None, &mut idx)?;
        let mut out = Vec::with_capacity(self.tables.len());
        for (l, table) in self.tables.iter().enumerate() {
            let mut rows = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
            table
                .read_rows(&idx[l * ENGRAM_COLS..(l + 1) * ENGRAM_COLS], &mut rows)
                .with_context(|| format!("reading engram rows of layer {l} for token {token}"))?;
            out.push(rows);
        }
        Ok(out)
    }

    /// Write this stack layer's lookup into the HC copies of the stream, if the
    /// layer carries an engram. Returns whether the stream was updated, so a
    /// caller can COUNT the applications rather than assume them.
    pub fn apply_layer(
        &self, stack_layer: usize, h: &mut [f32], lookup: &[Vec<f32>],
    ) -> Result<bool> {
        let Some(l) = self.layer_ids.iter().position(|&id| id == stack_layer) else {
            return Ok(false);
        };
        if lookup.len() != self.tables.len() {
            bail!(
                "engram lookup covers {} layers, expected {}",
                lookup.len(),
                self.tables.len()
            );
        }
        self.gates[l]
            .apply(h, &lookup[l], stack_layer)
            .with_context(|| format!("applying the engram of stack layer {stack_layer}"))?;
        // The reference's `engram_out-L`: the stream AFTER the lookup is added.
        crate::decode_step::oracle_tap(&format!("engram_out-{stack_layer}"), h);
        Ok(true)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// A row of zero codes decodes to zeros whatever the scale.
    #[test]
    fn zero_codes_decode_to_zero() {
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        raw[ENGRAM_DIM..].fill(120);
        let mut out = [1.0f32; ENGRAM_DIM];
        decode_engram_row(&raw, &mut out).unwrap();
        assert!(out.iter().all(|&v| v == 0.0), "{:?}", &out[..8]);
    }

    /// The E4M3 grid matches the magnitude table the attention path already
    /// uses, so the two decoders cannot drift apart silently.
    #[test]
    fn e4m3_matches_the_attention_grid() {
        for i in 0..127u8 {
            let mine = engram_e4m3(i);
            // (1 + mant/8) * 2^(exp-7), the attention spelling.
            let exp = ((i >> 3) & 15) as i32;
            let mant = (i & 7) as f32;
            let theirs = if exp == 0 {
                mant * 0.001_953_125
            } else {
                (1.0 + mant * 0.125) * 2f32.powi(exp - 7)
            };
            assert_eq!(mine, theirs, "code {i}");
            assert_eq!(engram_e4m3(i | 128), -theirs, "code {} (negative)", i | 128);
        }
    }

    /// The BF16 rounding step is applied, and it is round-to-nearest-EVEN.
    ///
    /// This is the step a reimplementation drops. A decoded value that keeps
    /// its full f32 mantissa is within tolerance of the right answer on every
    /// magnitude check, so only a bit-level assertion catches its absence.
    #[test]
    fn decode_rounds_to_bf16_not_to_full_f32() {
        // BF16 keeps the upper 16 bits, so the tie is lower-half == 0x8000 --
        // NOT 0x4000, which is only a quarter of the way and rounds down under
        // every rule. Both directions of nearest-even, and both are cases where
        // truncation gives a different answer than the reference:
        //   0x3f81_8000  tie, upper 0x3f81 is ODD  -> up to 0x3f82 (trunc: 0x3f81)
        //   0x3f80_8000  tie, upper 0x3f80 is EVEN -> down to 0x3f80
        assert_eq!(round_to_bf16(f32::from_bits(0x3f81_8000)).to_bits(), 0x3f82_0000);
        assert_eq!(round_to_bf16(f32::from_bits(0x3f80_8000)).to_bits(), 0x3f80_0000);
        // either side of the tie goes the ordinary way
        assert_eq!(round_to_bf16(f32::from_bits(0x3f80_4000)).to_bits(), 0x3f80_0000);
        assert_eq!(round_to_bf16(f32::from_bits(0x3f80_c000)).to_bits(), 0x3f81_0000);
        // and a value needing no rounding is untouched
        assert_eq!(round_to_bf16(1.0).to_bits(), 1.0f32.to_bits());

        // End to end: every decoded value must already be a BF16 number.
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        for (j, b) in raw[..ENGRAM_DIM].iter_mut().enumerate() {
            *b = (j % 120) as u8;
        }
        raw[ENGRAM_DIM..].fill(130);
        let mut out = [0.0f32; ENGRAM_DIM];
        decode_engram_row(&raw, &mut out).unwrap();
        for (j, v) in out.iter().enumerate() {
            assert_eq!(v.to_bits() & 0xffff, 0, "value {j} = {v} kept f32 mantissa bits");
        }
    }

    /// Each scale covers exactly 32 values, so bumping one scale moves one
    /// contiguous group of 32 and nothing else.
    #[test]
    fn one_scale_covers_thirty_two_values() {
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        raw[..ENGRAM_DIM].fill(0x38); // 1.0
        raw[ENGRAM_DIM..].fill(127); // 2^0
        let mut base = [0.0f32; ENGRAM_DIM];
        decode_engram_row(&raw, &mut base).unwrap();
        assert!(base.iter().all(|&v| v == 1.0));

        raw[ENGRAM_DIM + 3] = 128; // 2^1 over values 96..128
        let mut bumped = [0.0f32; ENGRAM_DIM];
        decode_engram_row(&raw, &mut bumped).unwrap();
        for j in 0..ENGRAM_DIM {
            let want = if (96..128).contains(&j) { 2.0 } else { 1.0 };
            assert_eq!(bumped[j], want, "value {j}");
        }
    }

    /// NaN codings are refused rather than propagated.
    #[test]
    fn nan_codings_are_refused() {
        let mut raw = [0u8; ENGRAM_ROW_BYTES];
        raw[ENGRAM_DIM..].fill(127);
        raw[5] = 127;
        let mut out = [0.0f32; ENGRAM_DIM];
        assert!(decode_engram_row(&raw, &mut out).is_err(), "code 127 is E4M3 NaN");
        raw[5] = 255;
        assert!(decode_engram_row(&raw, &mut out).is_err(), "code 255 is -NaN");

        let mut raw2 = [0u8; ENGRAM_ROW_BYTES];
        raw2[ENGRAM_DIM..].fill(127);
        raw2[ENGRAM_DIM + 1] = 255;
        assert!(decode_engram_row(&raw2, &mut out).is_err(), "scale 255 is E8M0 NaN");
    }



    /// The IQ4_NL row decode against the non-linear table itself, not against
    /// another copy of the code: with a block scale of exactly 1.0 the 16 grid
    /// points ARE the decoded values, and all of them are integers below 256, so
    /// BF16 rounding is the identity and cannot hide a wrong index.
    #[test]
    fn iq4nl_row_decodes_through_the_kvalues_grid() {
        // ggml's kvalues_iq4nl, written out here so the test does not read the
        // same table the decoder reads.
        const GRID: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
        let mut raw = vec![0u8; ENGRAM_ROW_BYTES_IQ4_NL];
        for b in 0..ENGRAM_DIM / 32 {
            let o = b * 18;
            raw[o..o + 2].copy_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
            // value j takes the low nibble of qs[j], value j+16 the high nibble.
            for j in 0..16usize {
                raw[o + 2 + j] = (j as u8) | ((15 - j as u8) << 4);
            }
        }
        let mut out = vec![0.0f32; ENGRAM_DIM];
        decode_engram_row_iq4nl(&raw, &mut out).expect("decode");
        for b in 0..ENGRAM_DIM / 32 {
            for j in 0..16usize {
                assert_eq!(out[b * 32 + j], GRID[j] as f32, "block {b} value {j}");
                assert_eq!(out[b * 32 + 16 + j], GRID[15 - j] as f32, "block {b} value {}", j + 16);
            }
        }
        // A row sized for the OTHER encoding must be refused, not decoded short.
        assert!(
            decode_engram_row_iq4nl(&vec![0u8; ENGRAM_ROW_BYTES], &mut out).is_err(),
            "a 264-byte e4m3 row is not an IQ4_NL row"
        );
    }

    /// Minimal KV-only GGUF carrying the `ple.*` spelling, so the layout reader
    /// is exercised through the real metadata parser.
    ///
    /// `offsets_restart` writes the offsets the way they look at a glance --
    /// per-layer, restarting at 0 -- which is the wrong read this layout has to
    /// reject; the file's own offsets run across the whole combined table.
    fn write_ple_gguf(path: &std::path::Path, with_compressed_key: bool, offsets_restart: bool) {
        use std::io::Write;
        const P: [u32; ENGRAM_COLS] = [
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89,
        ];
        const Q: [u32; ENGRAM_COLS] = [
            97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181,
            191, 193, 197, 199, 211, 223,
        ];
        let mut buf: Vec<u8> = Vec::new();
        let mut kvs: Vec<u8> = Vec::new();
        let mut n_kv = 0u64;
        let ws = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let mut put_u32 = |b: &mut Vec<u8>, k: &str, v: u32, n: &mut u64| {
            ws(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
            *n += 1;
        };
        let mut arr_u32 = |b: &mut Vec<u8>, k: &str, v: &[u32], n: &mut u64| {
            ws(b, k);
            b.extend_from_slice(&9u32.to_le_bytes()); // Array
            b.extend_from_slice(&4u32.to_le_bytes()); // of U32
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            *n += 1;
        };
        ws(&mut kvs, "general.architecture");
        kvs.extend_from_slice(&8u32.to_le_bytes()); // String
        ws(&mut kvs, "deepseek41");
        n_kv += 1;

        let token_map: Vec<u32> = (0..8).collect();
        arr_u32(&mut kvs, "deepseek41.engram.token_map", &token_map, &mut n_kv);
        arr_u32(&mut kvs, "deepseek41.ple.layers", &[1, 14], &mut n_kv);
        put_u32(&mut kvs, "deepseek41.ple.ngram_size", ENGRAM_NGRAM as u32, &mut n_kv);
        put_u32(&mut kvs, "deepseek41.ple.heads_per_ngram", ENGRAM_HEADS as u32, &mut n_kv);
        put_u32(&mut kvs, "deepseek41.engram.pad_token_id", 2, &mut n_kv);
        if with_compressed_key {
            put_u32(&mut kvs, "deepseek41.engram.compressed_vocab_size", 8, &mut n_kv);
        }
        // U64 arrays, matching the real builds: the writer sized them for a
        // 768 M-row table, and the reader must take them that way.
        let mut arr_u64 = |b: &mut Vec<u8>, k: &str, v: &[u64], n: &mut u64| {
            ws(b, k);
            b.extend_from_slice(&9u32.to_le_bytes()); // Array
            b.extend_from_slice(&10u32.to_le_bytes()); // of U64
            b.extend_from_slice(&(v.len() as u64).to_le_bytes());
            for x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
            *n += 1;
        };
        let flat: Vec<u64> = P.iter().chain(Q.iter()).map(|&p| p as u64).collect();
        arr_u64(&mut kvs, "deepseek41.ple.head_vocab_sizes", &flat, &mut n_kv);
        let mut offsets = Vec::with_capacity(flat.len());
        let mut run = 0u64;
        for (i, &p) in flat.iter().enumerate() {
            if offsets_restart && i == ENGRAM_COLS {
                run = 0;
            }
            offsets.push(run);
            run += p;
        }
        arr_u64(&mut kvs, "deepseek41.ple.head_offsets", &offsets, &mut n_kv);
        // Odd, distinct, and inside validate's overflow bound for a vocab of 8.
        ws(&mut kvs, "deepseek41.ple.layer_multipliers");
        kvs.extend_from_slice(&9u32.to_le_bytes());
        kvs.extend_from_slice(&10u32.to_le_bytes()); // of U64
        kvs.extend_from_slice(&(8u64).to_le_bytes());
        for m in [3u64, 5, 7, 9, 11, 13, 15, 17] {
            kvs.extend_from_slice(&m.to_le_bytes());
        }
        n_kv += 1;

        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // no tensors: the layout is metadata only
        buf.extend_from_slice(&n_kv.to_le_bytes());
        buf.extend_from_slice(&kvs);
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&buf).unwrap();
        f.flush().unwrap();
    }

    /// The `ple.*` spelling every published V4.1 GGUF uses must produce the same
    /// shape of layout the old `engram.*` keys did: 24 primes per layer, rows
    /// tiled by them, multipliers split layer-major, and `pad_id` COMPRESSED.
    #[test]
    fn the_ple_spelling_yields_a_validated_layout() {
        for with_key in [true, false] {
            let path = std::env::temp_dir().join(format!("ds4_engram_ple_{with_key}.gguf"));
            write_ple_gguf(&path, with_key, false);
            let g = crate::gguf::GgufFile::open(&path).expect("open ple gguf");
            let l = EngramLayout::from_gguf(&g).expect("ple layout");
            // 963 = the sum of the first 24 primes, which is what P holds.
            assert_eq!(l.rows[0], 963, "layer 0 rows are the sum of its 24 primes");
            assert_eq!(l.primes[0][0], 2);
            assert_eq!(l.primes[1][0], 97, "layer 1 starts a new band of primes");
            assert_eq!(l.multipliers[0][0], 3);
            assert_eq!(l.multipliers[1][0], 11, "multipliers split layer-major");
            // pad_token_id 2 maps through token_map, which is identity here --
            // the point is that it went through it at all.
            assert_eq!(l.pad_id, 2);
            assert_eq!(l.compressed_vocab_size, 8, "explicit when given, derived when not");
            std::fs::remove_file(&path).ok();
        }
    }

    /// Per-layer offsets restarting at zero is the plausible misreading, and it
    /// must fail loudly: the file's offsets run across the combined table, so a
    /// restart would place layer 1's rows on top of layer 0's.
    #[test]
    fn per_layer_restarting_offsets_are_refused() {
        let path = std::env::temp_dir().join("ds4_engram_ple_restart.gguf");
        write_ple_gguf(&path, true, true);
        let g = crate::gguf::GgufFile::open(&path).expect("open");
        let err = EngramLayout::from_gguf(&g).expect_err("restarting offsets must be refused");
        let msg = format!("{err}");
        assert!(msg.contains("head_offsets"), "the refusal must name the array: {msg}");
        std::fs::remove_file(&path).ok();
    }

    /// A layout whose primes tile each layer's table exactly, for hash tests.
    fn toy_layout() -> EngramLayout {
        let mut primes = [[0u32; ENGRAM_COLS]; ENGRAM_LAYERS];
        // 24 distinct small primes per layer; the two layers differ so a
        // layer mix-up is visible.
        const P: [u32; 24] = [
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79,
            83, 89,
        ];
        const Q: [u32; 24] = [
            97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179,
            181, 191, 193, 197, 199, 211, 223,
        ];
        primes[0] = P;
        primes[1] = Q;
        let rows = [P.iter().sum::<u32>(), Q.iter().sum::<u32>()];
        EngramLayout {
            token_map: (0..64u32).map(|t| t % 16).collect(),
            compressed_vocab_size: 16,
            pad_id: 2,
            rows,
            // Odd, distinct, and inside the validator's overflow bound:
            // i64::MAX / compressed_vocab_size, which is ~2^59 for a vocab of
            // 16. The 64-bit mixing constants do NOT fit here -- the real file's
            // multipliers are smaller because its compressed vocab is 99092.
            multipliers: [
                [0x0123_4567_89ab_cdef, 0x0234_5678_9abc_def1, 0x0345_6789_abcd_ef03, 0x0456_789a_bcde_f005],
                [0x0567_89ab_cdef_0007, 0x0678_9abc_def0_1009, 0x0789_abcd_ef01_200b, 0x079a_bcde_f012_300d],
            ],
            primes,
        }
    }

    /// Every row a layout can produce lands inside its own layer's table, and
    /// each column owns a disjoint band. This is what the prime-sum invariant
    /// buys, so hashing needs no per-row bounds check.
    #[test]
    fn rows_stay_inside_each_layers_table() {
        let l = toy_layout();
        l.validate().unwrap();
        let tokens: Vec<i32> = (0..40).collect();
        let mut rows = vec![0u32; tokens.len() * ENGRAM_ROWS_PER_TOKEN];
        let mut h = EngramHistory::default();
        l.hash(&mut h, &tokens, None, &mut rows).unwrap();

        for (t, chunk) in rows.chunks(ENGRAM_ROWS_PER_TOKEN).enumerate() {
            for layer in 0..ENGRAM_LAYERS {
                let mut offset = 0u32;
                for col in 0..ENGRAM_COLS {
                    let prime = l.primes[layer][col];
                    let r = chunk[layer * ENGRAM_COLS + col];
                    assert!(
                        r >= offset && r < offset + prime,
                        "token {t} layer {layer} col {col}: row {r} outside band [{offset}, {})",
                        offset + prime
                    );
                    assert!(r < l.rows[layer], "row {r} past layer {layer} table");
                    offset += prime;
                }
                assert_eq!(offset, l.rows[layer], "bands must tile the table");
            }
        }
    }

    /// `blocked` is sticky: with a cold history only the newest slot is real,
    /// and everything older pads -- so a 1-token prefix cannot hash like a
    /// 4-token one that happens to share its newest token.
    #[test]
    fn a_cold_history_pads_everything_older() {
        let l = toy_layout();
        let mut cold = EngramHistory::default();
        let mut a = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut cold, &[7], None, &mut a).unwrap();

        // Same newest token, but a WARM history: must hash differently.
        let mut warm = EngramHistory { tail: [1, 2, 3] };
        let mut b = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut warm, &[7], None, &mut b).unwrap();
        assert_ne!(a, b, "history must participate in the hash");

        // And an explicitly all-pad history reproduces the cold result, which
        // is what "sticky" means: the dead slots became pad_id, not garbage.
        let pad = l.pad_id as i32;
        let mut padded = EngramHistory { tail: [pad, pad, pad] };
        let mut c = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut padded, &[7], None, &mut c).unwrap();
        assert_eq!(a, c, "dead slots must hash as pad_id");
    }

    /// The history shifts newest-first, so the same 4-gram reached by different
    /// routes gives the same rows.
    #[test]
    fn history_advances_newest_first() {
        let l = toy_layout();
        let mut stepwise = EngramHistory::default();
        let mut sink = vec![0u32; 3 * ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut stepwise, &[5, 6, 7], None, &mut sink).unwrap();
        // After 5,6,7 the tail is newest-first 7,6,5.
        assert_eq!(stepwise.tail, [l.token_map[7] as i32, l.token_map[6] as i32, l.token_map[5] as i32]);

        let mut one_shot = EngramHistory::default();
        let mut all = vec![0u32; 4 * ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut one_shot, &[5, 6, 7, 8], None, &mut all).unwrap();
        let mut tail_only = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut stepwise, &[8], None, &mut tail_only).unwrap();
        assert_eq!(
            &all[3 * ENGRAM_ROWS_PER_TOKEN..],
            &tail_only[..],
            "hashing in one call or three must agree on the 4th token"
        );
    }

    /// A masked position contributes nothing to the history, and still emits a
    /// full stride of rows so the caller's indexing does not shift.
    #[test]
    fn a_masked_position_keeps_the_stride_and_kills_the_ngram() {
        let l = toy_layout();
        let mut h = EngramHistory::default();
        let tokens = [5i32, 6, 7, 8];
        let mask = [1u8, 0, 1, 1];
        let mut rows = vec![0u32; tokens.len() * ENGRAM_ROWS_PER_TOKEN];
        l.hash(&mut h, &tokens, Some(&mask), &mut rows).unwrap();
        assert_eq!(rows.len(), tokens.len() * ENGRAM_ROWS_PER_TOKEN);
        // Token 1 was masked, so it entered the history as DEAD and then aged
        // like any other slot. After 4 tokens the tail is newest-first
        // [8, 7, DEAD] -- the dead slot has reached position 2, and every
        // n-gram that still reaches it is padded from there back.
        assert_eq!(
            h.tail,
            [l.token_map[8] as i32, l.token_map[7] as i32, ENGRAM_DEAD],
            "the masked position ages through the history as dead"
        );

        // The masked position's own rows are the all-pad n-gram: current is
        // DEAD, so sticky blocking pads every slot.
        let mut pad_only = EngramHistory::default();
        let mut expect = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        let pad = l.pad_id as i32;
        pad_only.tail = [pad, pad, pad];
        l.hash(&mut pad_only, &[l.pad_id as i32], None, &mut expect).unwrap();
        assert_eq!(
            &rows[ENGRAM_ROWS_PER_TOKEN..2 * ENGRAM_ROWS_PER_TOKEN],
            &expect[..],
            "a masked position hashes as the all-pad n-gram"
        );
    }

    /// The prime-sum invariant is what catches a wrong read of the flat arrays.
    /// A layer-transposed split does not tile the table and must be refused.
    #[test]
    fn a_transposed_prime_split_is_refused() {
        let good = toy_layout();
        good.validate().unwrap();

        let mut bad = good.clone();
        let (a, b) = (bad.primes[0][0], bad.primes[1][0]);
        bad.primes[0][0] = b;
        bad.primes[1][0] = a;
        assert!(
            bad.validate().is_err(),
            "moving a prime between layers breaks the tiling and must be caught"
        );

        let mut even = good.clone();
        even.multipliers[0][2] += 1; // make it even
        assert!(even.validate().is_err(), "an even multiplier must be refused");

        let mut small = good.clone();
        small.primes[1][5] = 1;
        assert!(small.validate().is_err(), "a prime below 2 must be refused");

        let mut oob = good.clone();
        oob.token_map[3] = oob.compressed_vocab_size;
        assert!(oob.validate().is_err(), "a token_map entry past the compressed vocab");
    }

    /// Out-of-range input is refused rather than indexing past the map.
    #[test]
    fn hash_refuses_bad_input() {
        let l = toy_layout();
        let mut h = EngramHistory::default();
        let mut rows = vec![0u32; ENGRAM_ROWS_PER_TOKEN];
        assert!(l.hash(&mut h, &[-1], None, &mut rows).is_err(), "negative token");
        assert!(l.hash(&mut h, &[9999], None, &mut rows).is_err(), "token past vocab");
        let mut short = vec![0u32; ENGRAM_ROWS_PER_TOKEN - 1];
        assert!(l.hash(&mut h, &[1], None, &mut short).is_err(), "short row buffer");
        assert!(
            l.hash(&mut h, &[1, 2], Some(&[1]), &mut rows).is_err(),
            "mask length must match"
        );
    }

    /// Against the real model file, when one is pointed at by DS4_V41_GGUF.
    ///
    /// Reads the layout out of the metadata and validates it, which exercises
    /// the layer-major split of `primes`/`multipliers` against the file that
    /// motivated it -- the prime-sum invariant is the check that the split is
    /// the right way round.
    #[test]
    fn real_v41_layout_validates() {
        let Ok(path) = std::env::var("DS4_V41_GGUF") else {
            eprintln!("DS4_V41_GGUF unset; skipping the real-file engram layout check");
            return;
        };
        let g = crate::gguf::GgufFile::open(std::path::Path::new(&path)).expect("open");
        let l = EngramLayout::from_gguf(&g).expect("engram layout");
        assert_eq!(l.token_map.len(), 129_280, "V4.1 vocab");
        assert_eq!(l.compressed_vocab_size, 99_092);
        assert_eq!(l.pad_id, 2);
        for layer in 0..ENGRAM_LAYERS {
            let sum: u64 = l.primes[layer].iter().map(|&p| p as u64).sum();
            assert_eq!(sum, l.rows[layer] as u64, "layer {layer} primes tile the table");
            eprintln!("layer {layer}: {} rows from 24 primes", l.rows[layer]);
        }
        // And the row count matches the engram tensor's own second dimension.
        for (i, t) in g.tensors.iter().filter(|t| t.name.contains("engram_embd")).enumerate() {
            assert_eq!(t.dims[0], ENGRAM_ROW_BYTES as u64, "{}", t.name);
            assert_eq!(t.dims[1], l.rows[i] as u64, "{} rows vs metadata", t.name);
        }
        // The combined form states ENGRAM_DIM values per row (the encoding
        // supplies the byte width) and holds every layer's band, so its row
        // count is the sum over layers.
        for t in g.tensors.iter().filter(|t| t.name == "per_layer_token_embd.weight") {
            assert_eq!(t.dims[0], ENGRAM_DIM as u64, "{}", t.name);
            let total: u64 = l.rows.iter().map(|&r| r as u64).sum();
            assert_eq!(t.dims[1], total, "{} rows vs the sum of both layers' bands", t.name);
        }
    }


    /// Build a table file with `rows` distinguishable rows after `pad` bytes of
    /// leading junk, so the reader's offset arithmetic has something to get
    /// wrong. Row `i` holds code `i % 120` in every slot and scale 127 (2^0).
    fn write_toy_table(pad: usize, rows: u32) -> (tempfile_shim::TempPath, Vec<Vec<f32>>) {
        use std::io::Write;
        let path = tempfile_shim::TempPath::new("engram_toy");
        let mut f = std::fs::File::create(&path.0).unwrap();
        f.write_all(&vec![0xABu8; pad]).unwrap();
        let mut expect = Vec::new();
        for i in 0..rows {
            let mut raw = [0u8; ENGRAM_ROW_BYTES];
            raw[..ENGRAM_DIM].fill((i % 120) as u8);
            raw[ENGRAM_DIM..].fill(127);
            f.write_all(&raw).unwrap();
            let mut want = vec![0.0f32; ENGRAM_DIM];
            decode_engram_row(&raw, &mut want).unwrap();
            expect.push(want);
        }
        f.flush().unwrap();
        (path, expect)
    }

    /// Rows come back from the offset they were written to, in order, decoded.
    #[test]
    fn table_reads_the_row_it_was_asked_for() {
        let (path, expect) = write_toy_table(4096, 40);
        let t = EngramTable::open(&path.0, 4096, 40).unwrap();
        assert_eq!(t.rows(), 40);

        // Individually, out of order -- a reader that ignored the index would
        // pass an in-order check.
        let mut got = vec![0.0f32; ENGRAM_DIM];
        for &r in &[39u32, 0, 17, 1, 38] {
            t.read_row(r, &mut got).unwrap();
            assert_eq!(got, expect[r as usize], "row {r}");
        }

        // And as a batch, which must preserve request order including repeats.
        let req = [7u32, 7, 0, 39, 12];
        let mut out = vec![0.0f32; req.len() * ENGRAM_DIM];
        t.read_rows(&req, &mut out).unwrap();
        for (i, &r) in req.iter().enumerate() {
            assert_eq!(
                &out[i * ENGRAM_DIM..(i + 1) * ENGRAM_DIM],
                &expect[r as usize][..],
                "batch slot {i} (row {r})"
            );
        }
    }

    /// The extent check is what makes a validated row index safe, so a file
    /// too short for the claimed rows must be refused at open.
    #[test]
    fn table_open_refuses_a_short_file() {
        let (path, _) = write_toy_table(0, 8);
        assert!(EngramTable::open(&path.0, 0, 8).is_ok());
        assert!(
            EngramTable::open(&path.0, 0, 9).is_err(),
            "9 rows do not fit in an 8-row file"
        );
        assert!(
            EngramTable::open(&path.0, ENGRAM_ROW_BYTES as u64, 8).is_err(),
            "8 rows do not fit after skipping one"
        );
        assert!(EngramTable::open(&path.0, 0, 0).is_err(), "a table needs rows");
    }

    /// An out-of-range request is refused, and a bad batch writes nothing.
    #[test]
    fn table_refuses_rows_past_the_end() {
        let (path, _) = write_toy_table(0, 8);
        let t = EngramTable::open(&path.0, 0, 8).unwrap();
        let mut one = vec![0.0f32; ENGRAM_DIM];
        assert!(t.read_row(8, &mut one).is_err(), "row 8 of an 8-row table");

        let mut out = vec![9.0f32; 2 * ENGRAM_DIM];
        assert!(t.read_rows(&[0, 8], &mut out).is_err());
        assert!(
            out.iter().all(|&v| v == 9.0),
            "a rejected batch must not have written a partial result"
        );
    }


    /// Builds a kv projection whose column 0 is the wanted output, so a lookup
    /// of rows = [1, 0, 0, ...] reproduces exactly that output. Keeps the
    /// synthetic cases readable without a 6144-wide matrix literal.
    fn kv_from_column(out: &[f32]) -> Vec<f32> {
        let d_in = ENGRAM_COLS * ENGRAM_DIM;
        let mut kv = vec![0.0f32; out.len() * d_in];
        for (o, &v) in out.iter().enumerate() {
            kv[o * d_in] = v;
        }
        kv
    }

    /// `blk.N.engram_kv.weight` is Q6_K in the published build, so ggml quantises
    /// the engram rows to Q8_K (one 256-element super-block per row) before the
    /// integer dot. The gate must REACH this site: round 236 wired it through nine
    /// decode sites and missed this one, and a gate that does nothing here is
    /// indistinguishable from a gate that is absent -- which is what made blocks 1
    /// and 14 the first to diverge from the reference.
    #[test]
    fn the_ggml_gate_rounds_the_engram_rows_before_the_kv_projection() {
        // Gate-FLIPPING test: take the crate-wide env lock in write mode.
        let _env = crate::ENV_LOCK.write().unwrap_or_else(|p| p.into_inner());
        let prev = std::env::var("DS4_GGML_ACT_Q8K").ok();
        std::env::remove_var("DS4_GGML_ACT_Q8K");

        // Column 0 of this projection is key = [1,1,1,1], value = [2,0,0,0], so
        // only rows[0] reaches the output. rows[1] = 1.0 sets the super-block
        // scale, which puts rows[0] = 0.3 at 0.3*127 = 38.1 -> q = 38: a lane that
        // is NOT the block max is exactly the lane a block quantiser moves.
        let kv = kv_from_column(&[1.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0]);
        let mut rows = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
        rows[0] = 0.3;
        rows[1] = 1.0;
        let g = EngramGate::new(4, 1, 1e-20, kv, vec![1.0; 4]).unwrap();

        let mut off = vec![1.0f32; 4];
        g.apply(&mut off, &rows, 1).unwrap();
        std::env::set_var("DS4_GGML_ACT_Q8K", "1");
        let mut on = vec![1.0f32; 4];
        g.apply(&mut on, &rows, 1).unwrap();
        std::env::remove_var("DS4_GGML_ACT_Q8K");
        if let Some(v) = prev {
            std::env::set_var("DS4_GGML_ACT_Q8K", v);
        }

        assert_ne!(
            off, on,
            "the ggml activation gate did not reach the engram kv projection"
        );
        // The dot is invariant to a uniform scale of the key (rstd divides it
        // out), so the gate is unchanged and the whole difference is in the
        // VALUE the stream receives: 2 * 38/127 instead of 2 * 0.3.
        let gate = 1.0f32 / (1.0 + (-(2.0f32.sqrt())).exp());
        let want_on = 1.0 + gate * 2.0 * (38.0 / 127.0);
        assert!(
            (on[0] - want_on).abs() < 1e-5,
            "engram value under the ggml gate is {}, expected {want_on}",
            on[0]
        );
    }

    /// Why the IQ4_NL path does NOT round to BF16 while the original container
    /// could: a value from the `e4m3_e8m0_32_row264` table is `(8+m) * 2^k` with
    /// `m` in 0..7 -- four significant bits, which BF16's eight hold exactly. So
    /// the rounding was a no-op there, and it is NOT one on an IQ4_NL value (an
    /// f16 block scale times a 4-bit grid point). Swept over every code and every
    /// scale that yields a normal f32.
    #[test]
    fn round_to_bf16_is_the_identity_on_the_e4m3_times_power_of_two_grid() {
        let mut checked = 0usize;
        for code in 0u16..256 {
            let code = code as u8;
            // E4M3 NaN: the quantiser never writes it, and decode refuses it.
            if (code & 127) == 127 {
                continue;
            }
            for scale in 0u16..255 {
                let v = engram_e4m3(code) * exp2i(scale as i32 - 127);
                if !v.is_normal() {
                    continue;
                }
                assert_eq!(
                    round_to_bf16(v).to_bits(),
                    v.to_bits(),
                    "code {code:#04x} scale {scale}: BF16 rounding moved {v}"
                );
                checked += 1;
            }
        }
        assert!(checked > 10_000, "swept only {checked} grid points");
    }

    /// The IQ4_NL row decode is ggml's dequantisation and nothing else. The
    /// second assertion keeps the first honest: a fixture that happened to sit on
    /// the BF16 grid would pass even if the rounding were still there.
    #[test]
    fn iq4_nl_rows_decode_to_exactly_ggmls_dequantisation() {
        let mut raw = vec![0u8; ENGRAM_ROW_BYTES_IQ4_NL];
        for b in 0..ENGRAM_DIM / 32 {
            let off = b * 18;
            // f16 0x2E66 ~ 0.09998: a scale with a full mantissa, so the product
            // with a grid point needs more than BF16's eight bits.
            raw[off] = 0x66;
            raw[off + 1] = 0x2E;
            for q in 0..16 {
                raw[off + 2 + q] = ((b * 16 + q) as u8).wrapping_mul(37).wrapping_add(11);
            }
        }
        let want = crate::glm5_stream::dequant_iq4_nl(&raw);
        let mut got = vec![0.0f32; ENGRAM_DIM];
        decode_engram_row_iq4nl(&raw, &mut got).unwrap();
        let moved = got
            .iter()
            .zip(want.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(moved, 0, "{moved} values differ from ggml's dequantisation");
        let off_grid = want
            .iter()
            .filter(|&&v| round_to_bf16(v).to_bits() != v.to_bits())
            .count();
        assert!(
            off_grid > 0,
            "the fixture sits on the BF16 grid, so it cannot detect the rounding"
        );
    }

    fn unit_rows() -> Vec<f32> {
        let mut rows = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
        rows[0] = 1.0;
        rows
    }

    /// The gate is the sigmoid of the SIGNED SQUARE ROOT of the dot product
    /// normalised per copy, and the value it scales is added to the stream.
    ///
    /// d_model = 4, one copy, key = all ones, value = [2, 0, 0, 0], gate = ones,
    /// stream = all ones. Then mean(h^2) = mean(key^2) = 1, so rstd = 1 and
    /// dot = 4 / sqrt(4) = 2, which gates sqrt(2) through the sigmoid.
    #[test]
    fn the_gate_is_the_sigmoid_of_the_signed_root_of_the_normalised_dot() {
        let kv = kv_from_column(&[1.0, 1.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0]);
        let g = EngramGate::new(4, 1, 1e-20, kv, vec![1.0; 4]).unwrap();
        let mut h = vec![1.0f32; 4];
        g.apply(&mut h, &unit_rows(), 1).unwrap();
        let want = 1.0 / (1.0 + (-(2.0f32.sqrt())).exp());
        assert!((want - 0.804_4).abs() < 1e-3, "sanity on the expected gate: {want}");
        assert!((h[0] - (1.0 + want * 2.0)).abs() < 1e-5, "h[0] = {}", h[0]);
        for &v in &h[1..] {
            assert!((v - 1.0).abs() < 1e-6, "a zero value entry must not move the stream: {v}");
        }
    }

    /// A key anti-aligned with the stream shuts the gate below a half; an
    /// aligned one opens it above. The sign has to survive the square root,
    /// which is why the reference takes copysign rather than sqrt of a square.
    #[test]
    fn the_sign_of_the_dot_decides_which_side_of_a_half_the_gate_falls() {
        let open = EngramGate::new(
            4, 1, 1e-20, kv_from_column(&[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), vec![1.0; 4],
        )
        .unwrap();
        let shut = EngramGate::new(
            4, 1, 1e-20, kv_from_column(&[-1.0, -1.0, -1.0, -1.0, 1.0, 0.0, 0.0, 0.0]),
            vec![1.0; 4],
        )
        .unwrap();
        let mut a = vec![1.0f32; 4];
        let mut b = vec![1.0f32; 4];
        open.apply(&mut a, &unit_rows(), 1).unwrap();
        shut.apply(&mut b, &unit_rows(), 1).unwrap();
        assert!(a[0] - 1.0 > 0.5, "an aligned key must open the gate past a half: {}", a[0]);
        assert!(b[0] - 1.0 < 0.5, "an anti-aligned key must shut it below a half: {}", b[0]);
    }

    /// A zero stream leaves the dot at zero, where the clamp decides the gate:
    /// sigmoid(sqrt(1e-6)) = sigmoid(1e-3), a hair above a half, not sigmoid(0).
    #[test]
    fn a_zero_stream_gates_on_the_clamp_not_on_zero() {
        let g = EngramGate::new(
            4, 1, 1e-20, kv_from_column(&[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), vec![1.0; 4],
        )
        .unwrap();
        let mut h = vec![0.0f32; 4];
        g.apply(&mut h, &unit_rows(), 1).unwrap();
        let want = 1.0 / (1.0 + (-(ENGRAM_GATE_CLAMP.sqrt())).exp());
        assert!((h[0] - want).abs() < 1e-6, "h[0] = {} want {want}", h[0]);
        assert!(h[0] > 0.5, "the clamp keeps the gate above a half: {}", h[0]);
    }

    /// Every copy gets the SAME value vector, each scaled by its own gate, so
    /// the two updates are parallel. That is the structural property a wrong
    /// split of the 25600 outputs into keys and value would break.
    #[test]
    fn the_copies_share_one_value_and_differ_only_by_their_gate() {
        let mut out = vec![0.0f32; 4 * 2 + 4];
        out[..4].copy_from_slice(&[1.0, 1.0, 1.0, 1.0]); // key of copy 0
        out[4..8].copy_from_slice(&[-1.0, -1.0, -1.0, -1.0]); // key of copy 1
        out[8..].copy_from_slice(&[0.5, -0.25, 1.0, 2.0]); // the shared value
        let g = EngramGate::new(4, 2, 1e-20, kv_from_column(&out), vec![1.0; 8]).unwrap();
        let before = vec![1.0f32; 8];
        let mut h = before.clone();
        g.apply(&mut h, &unit_rows(), 1).unwrap();
        let d0: Vec<f32> = (0..4).map(|i| h[i] - before[i]).collect();
        let d1: Vec<f32> = (0..4).map(|i| h[4 + i] - before[4 + i]).collect();
        // d0 = g0 * value and d1 = g1 * value, so d0[i] * d1[j] == d0[j] * d1[i].
        for i in 0..4 {
            for j in 0..4 {
                let (l, r) = (d0[i] * d1[j], d0[j] * d1[i]);
                assert!((l - r).abs() < 1e-6, "updates are not parallel at {i},{j}: {l} vs {r}");
            }
        }
        assert!(d0[0] > d1[0], "the aligned copy must take more of the value");
    }

    /// Mis-shaped inputs are refused rather than silently reinterpreted.
    #[test]
    fn the_gate_refuses_shapes_it_cannot_mean() {
        let kv = kv_from_column(&[1.0; 8]);
        assert!(EngramGate::new(4, 1, 1e-20, vec![0.0; 7], vec![1.0; 4]).is_err());
        assert!(EngramGate::new(4, 1, 1e-20, kv.clone(), vec![1.0; 3]).is_err());
        assert!(EngramGate::new(4, 1, 0.0, kv.clone(), vec![1.0; 4]).is_err());
        assert!(EngramGate::new(0, 1, 1e-20, kv.clone(), vec![]).is_err());
        let g = EngramGate::new(4, 1, 1e-20, kv, vec![1.0; 4]).unwrap();
        assert!(g.apply(&mut [0.0; 3], &unit_rows(), 1).is_err());
        assert!(g.apply(&mut [0.0; 4], &[0.0; 16], 1).is_err());
    }
    /// Against the real table, when DS4_V41_GGUF points at a model.
    ///
    /// Opens the engram tensor at its real offset and reads rows the hash
    /// actually produces, which ties the three pieces together: layout -> row
    /// indices -> decoded values.
    #[test]
    fn real_v41_table_reads_hashed_rows() {
        let Ok(path) = std::env::var("DS4_V41_GGUF") else {
            eprintln!("DS4_V41_GGUF unset; skipping the real-file engram table check");
            return;
        };
        let p = std::path::Path::new(&path);
        let g = crate::gguf::GgufFile::open(p).expect("open");
        let layout = EngramLayout::from_gguf(&g).expect("layout");

        // Two layouts in the wild: per-layer `blk.N.engram_embd` tensors (I8
        // rows) or ONE combined `per_layer_token_embd` tensor (IQ4_NL), whose
        // layer-0 band starts at row 0 — which is why the same offset serves
        // both. A metadata-only shard carries neither, and that is a skip, not a
        // failure: the table lives in a later shard of a split file.
        // The published files are SPLIT: shard 1 carries the metadata and no
        // tensors at all, and the table sits in a later shard. So search every
        // shard for the tensor and open the one that holds it, reading the
        // layout from shard 0 (above) either way.
        let shards = crate::glm5_stream::discover_shards_pub(p).expect("discover shards");
        let mut found: Option<(std::path::PathBuf, u64, crate::gguf::GgmlType, String)> = None;
        for sp in &shards {
            let sg = crate::gguf::GgufFile::open(sp).expect("open shard");
            if let Some(t) = sg.tensors.iter().find(|t| {
                t.name == "blk.1.engram_embd.weight" || t.name == "per_layer_token_embd.weight"
            }) {
                found = Some((
                    sp.clone(),
                    sg.tensor_data_offset + t.offset,
                    t.ttype,
                    t.name.clone(),
                ));
                break;
            }
        }
        let Some((tpath, data_off, ttype, tname)) = found else {
            eprintln!(
                "no shard of {} carries an engram table tensor; skipping the row read",
                p.display()
            );
            return;
        };
        let enc = EngramEncoding::from_ggml(ttype).expect("engram table encoding");
        eprintln!("engram table {tname} is {ttype:?} ({enc:?}) in {}", tpath.display());
        let table = EngramTable::open_encoded(&tpath, data_off, layout.rows[0], enc)
            .expect("open table");
        assert_eq!(table.rows(), layout.rows[0]);

        // Hash a short prompt and read layer 0's 24 rows for its last token.
        let tokens: Vec<i32> = vec![100, 200, 300, 400, 500];
        let mut rows = vec![0u32; tokens.len() * ENGRAM_ROWS_PER_TOKEN];
        let mut h = EngramHistory::default();
        layout.hash(&mut h, &tokens, None, &mut rows).expect("hash");
        let last = &rows[(tokens.len() - 1) * ENGRAM_ROWS_PER_TOKEN..];
        let layer0 = &last[..ENGRAM_COLS];

        let mut out = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
        table.read_rows(layer0, &mut out).expect("read hashed rows");
        let finite = out.iter().filter(|v| v.is_finite()).count();
        assert_eq!(finite, out.len(), "every decoded engram value must be finite");
        let peak = out.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(peak > 0.0 && peak < 1e4, "decoded engram peak {peak} is implausible");
        eprintln!(
            "layer 0: read {} hashed rows, peak |v| {peak:.4}, rows {:?}..",
            ENGRAM_COLS,
            &layer0[..4]
        );
    }


    /// Against the real weights, when DS4_V41_GGUF points at a published V4.1
    /// GGUF: build the engram gate of layer 1 out of the files own tensors and
    /// write a real lookup into a stream.
    ///
    /// This closes the loop the other real-file tests leave open -- layout ->
    /// row indices -> decoded rows -> RESIDUAL UPDATE -- and it is the first
    /// check that the two weights the published build ships (engram_kv Q6_K
    /// [6144, 25600] and engram_gate F32 [5120, 4]) mean what the reference
    /// says they mean. Dequantizing the projection takes ~630 MB, which is why
    /// it is gated on the env var like the other real-file checks.
    #[test]
    fn real_v41_engram_gate_writes_a_lookup_into_the_stream() {
        let Ok(path) = std::env::var("DS4_V41_GGUF") else {
            eprintln!("DS4_V41_GGUF unset; skipping the real-file engram gate check");
            return;
        };
        let p = std::path::Path::new(&path);
        let g0 = crate::gguf::GgufFile::open(p).expect("open");
        let layout = EngramLayout::from_gguf(&g0).expect("layout");
        let d_model = crate::gguf::meta_u32(&g0, &["deepseek41.embedding_length"]).expect("d_model")
            as usize;
        let hc_mult = crate::gguf::meta_u32(&g0, &["deepseek41.hyper_connection.count"])
            .expect("hc count") as usize;
        let eps = crate::gguf::meta_f32(&g0, &["deepseek41.attention.layer_norm_rms_epsilon"])
            .expect("rms eps");

        // The two weights, wherever the split put them.
        let shards = crate::glm5_stream::discover_shards_pub(p).expect("shards");
        let mut want: std::collections::BTreeMap<String, (Vec<u8>, crate::gguf::GgmlType, Vec<u64>)> =
            Default::default();
        for sp in &shards {
            let sg = crate::gguf::GgufFile::open(sp).expect("open shard");
            let names = ["blk.1.engram_kv.weight", "blk.1.engram_gate.weight"];
            if !sg.tensors.iter().any(|t| names.contains(&t.name.as_str())) {
                continue;
            }
            let map = crate::layer_view::MmapSource::open(sp).expect("mmap shard");
            let bytes = map.as_slice();
            for t in sg.tensors.iter().filter(|t| names.contains(&t.name.as_str())) {
                let start = (sg.tensor_data_offset + t.offset) as usize;
                let len = sg.tensor_byte_size(t) as usize;
                want.insert(
                    t.name.clone(),
                    (bytes[start..start + len].to_vec(), t.ttype, t.dims.clone()),
                );
            }
        }
        let (Some(kv), Some(gate)) = (
            want.get("blk.1.engram_kv.weight"),
            want.get("blk.1.engram_gate.weight"),
        ) else {
            eprintln!("no shard of {} carries the engram weights; skipping", p.display());
            return;
        };
        eprintln!(
            "engram_kv {:?} {:?}, engram_gate {:?} {:?}, d_model {d_model}, hc_mult {hc_mult}, eps {eps:e}",
            kv.2, kv.1, gate.2, gate.1
        );
        assert_eq!(kv.2, vec![(ENGRAM_COLS * ENGRAM_DIM) as u64, (d_model * (hc_mult + 1)) as u64]);
        assert_eq!(gate.2, vec![d_model as u64, hc_mult as u64]);

        let gatew = EngramGate::from_raw(&kv.0, kv.1, &gate.0, gate.1, d_model, hc_mult, eps)
            .expect("engram gate from the real tensors");

        // Real rows for the last token of a short prompt, layer 0 of the two
        // engram layers (blk.1 is the first, so layer_hash_index 0).
        let mut found = None;
        for sp in &shards {
            let sg = crate::gguf::GgufFile::open(sp).expect("open shard");
            if let Some(t) = sg
                .tensors
                .iter()
                .find(|t| t.name == "per_layer_token_embd.weight")
            {
                found = Some((sp.clone(), sg.tensor_data_offset + t.offset, t.ttype));
                break;
            }
        }
        let Some((tpath, data_off, ttype)) = found else {
            eprintln!("no shard carries the engram table; skipping the update");
            return;
        };
        let enc = EngramEncoding::from_ggml(ttype).expect("encoding");
        let table = EngramTable::open_encoded(&tpath, data_off, layout.rows[0], enc).expect("table");
        let tokens: Vec<i32> = vec![100, 200, 300, 400, 500];
        let mut rows_idx = vec![0u32; tokens.len() * ENGRAM_ROWS_PER_TOKEN];
        let mut hist = EngramHistory::default();
        layout.hash(&mut hist, &tokens, None, &mut rows_idx).expect("hash");
        let last = &rows_idx[(tokens.len() - 1) * ENGRAM_ROWS_PER_TOKEN..];
        let mut rows = vec![0.0f32; ENGRAM_COLS * ENGRAM_DIM];
        table.read_rows(&last[..ENGRAM_COLS], &mut rows).expect("rows");

        // A plausible post-embedding stream: every copy the same unit-ish row.
        let before: Vec<f32> = (0..hc_mult * d_model)
            .map(|i| ((i % d_model) as f32 * 0.0007).sin() * 0.05)
            .collect();
        let mut h = before.clone();
        gatew.apply(&mut h, &rows, 1).expect("apply");
        assert!(h.iter().all(|v| v.is_finite()), "the update must stay finite");
        let moved = h.iter().zip(before.iter()).filter(|(a, b)| a != b).count();
        assert!(moved > d_model / 2, "only {moved} of {} values moved", h.len());
        // Every copy takes the same value vector, scaled by its own gate, so
        // the per-copy updates are parallel. A wrong key/value split of the
        // 25600 outputs would break exactly this.
        let delta = |c: usize| -> Vec<f32> {
            (0..d_model).map(|i| h[c * d_model + i] - before[c * d_model + i]).collect()
        };
        let (d0, d1) = (delta(0), delta(hc_mult - 1));
        let (n0, n1) = (
            d0.iter().map(|v| v * v).sum::<f32>().sqrt(),
            d1.iter().map(|v| v * v).sum::<f32>().sqrt(),
        );
        assert!(n0 > 0.0 && n1 > 0.0, "both copies must move: {n0} and {n1}");
        let cos = d0.iter().zip(d1.iter()).map(|(a, b)| a * b).sum::<f32>() / (n0 * n1);
        assert!((cos - 1.0).abs() < 1e-3, "per-copy updates are not parallel: cos {cos}");
        eprintln!(
            "layer 1 engram update: |d0| {n0:.5}, |d1| {n1:.5}, cos {cos:.6}, peak |h| {:.4}",
            h.iter().fold(0f32, |m, v| m.max(v.abs()))
        );
    }
    /// Minimal temp-path helper: this crate has no dev-dependency on tempfile
    /// and one test file does not justify adding one.
    mod tempfile_shim {
        pub struct TempPath(pub std::path::PathBuf);
        impl TempPath {
            pub fn new(tag: &str) -> Self {
                let mut p = std::env::temp_dir();
                let n = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos();
                p.push(format!("{tag}_{}_{n}.bin", std::process::id()));
                Self(p)
            }
        }
        impl Drop for TempPath {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
    }

    /// The row is 264 bytes for the reason the constants say it is.
    #[test]
    fn row_layout_is_values_then_scales() {
        assert_eq!(ENGRAM_DIM + ENGRAM_DIM / ENGRAM_SCALE_GROUP, ENGRAM_ROW_BYTES);
        assert_eq!(ENGRAM_DIM / ENGRAM_SCALE_GROUP, 8);
        let mut out = [0.0f32; ENGRAM_DIM];
        assert!(decode_engram_row(&[0u8; 263], &mut out).is_err());
        assert!(decode_engram_row(&[0u8; 265], &mut out).is_err());
    }

    /// The block-tensor name parse must be exact: a role that merely starts
    /// with the same letters is a DIFFERENT tensor, and reading it as the
    /// engram's would build a gate out of unrelated weights.
    #[test]
    fn a_block_tensor_index_is_read_only_from_an_exact_role() {
        assert_eq!(block_tensor_index("blk.1.engram_kv.weight", "engram_kv"), Some(1));
        assert_eq!(block_tensor_index("blk.14.engram_gate.weight", "engram_gate"), Some(14));
        assert_eq!(block_tensor_index("blk.1.engram_kv_b.weight", "engram_kv"), None);
        assert_eq!(block_tensor_index("blk.1.engram_kv.bias", "engram_kv"), None);
        assert_eq!(block_tensor_index("per_layer_token_embd.weight", "engram_kv"), None);
        assert_eq!(block_tensor_index("blk.x.engram_kv.weight", "engram_kv"), None);
    }

    /// Against the real model, when DS4_V41_GGUF points at a published V4.1
    /// GGUF: build the whole n-gram memory out of the file and write a real
    /// token's lookup into a stream at both engram layers.
    ///
    /// This is the piece the decode path calls, so it checks what the decode
    /// path depends on: both engram layers are found, their bands of the
    /// combined table are addressed separately, a non-engram layer is reported
    /// as not applied (rather than silently applying layer 0's weights), and
    /// the two layers move the stream by DIFFERENT amounts -- equal updates
    /// would mean both bands read the same rows.
    #[test]
    fn real_v41_runtime_applies_both_engram_layers() {
        let Ok(path) = std::env::var("DS4_V41_GGUF") else {
            eprintln!("DS4_V41_GGUF unset; skipping the real-file engram runtime check");
            return;
        };
        let p = std::path::Path::new(&path);
        let g = crate::gguf::GgufFile::open(p).expect("open");
        let d_model =
            crate::gguf::meta_u32(&g, &["deepseek41.embedding_length"]).expect("d_model") as usize;
        let hc_mult = crate::gguf::meta_u32(&g, &["deepseek41.hyper_connection.count"])
            .expect("hc count") as usize;
        let eps = crate::gguf::meta_f32(&g, &["deepseek41.attention.layer_norm_rms_epsilon"])
            .expect("rms eps");
        let rt = EngramRuntime::open(p, d_model, hc_mult, eps)
            .expect("the engram runtime must open on a V4.1 build")
            .expect("a V4.1 build carries engram tensors");
        eprintln!("engram runtime {rt:?}");
        assert_eq!(rt.layers(), ENGRAM_LAYERS);

        let mut hist = EngramHistory::default();
        let lookup = {
            // A few tokens so the n-gram is not all padding by the last one.
            let mut last = Vec::new();
            for tok in [100, 200, 300, 400, 500] {
                last = rt.lookup(&mut hist, tok).expect("lookup");
            }
            last
        };
        assert_eq!(lookup.len(), ENGRAM_LAYERS);
        for (l, rows) in lookup.iter().enumerate() {
            assert!(rows.iter().all(|v| v.is_finite()), "layer {l} decoded a non-finite row");
        }

        let before: Vec<f32> = (0..hc_mult * d_model)
            .map(|i| ((i % d_model) as f32 * 0.0007).sin() * 0.05)
            .collect();
        let mut moved = Vec::new();
        for &id in &rt.layer_ids {
            let mut h = before.clone();
            assert!(rt.apply_layer(id, &mut h, &lookup).expect("apply"), "layer {id} must apply");
            assert!(h.iter().all(|v| v.is_finite()));
            let delta: f32 = h
                .iter()
                .zip(before.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                .sqrt();
            assert!(delta > 0.0, "layer {id} wrote nothing into the stream");
            moved.push(delta);
        }
        // A layer with no engram must be reported as not applied and leave the
        // stream untouched.
        let plain = (0..).find(|i| !rt.layer_ids.contains(i)).unwrap();
        let mut h = before.clone();
        assert!(!rt.apply_layer(plain, &mut h, &lookup).expect("apply"));
        assert_eq!(h, before, "a layer without an engram must not be touched");
        assert!(
            (moved[0] - moved[1]).abs() > 1e-6,
            "both engram layers moved the stream identically ({moved:?}); the two table bands are reading the same rows"
        );
        eprintln!("engram layers {:?} moved the stream by {moved:?}", rt.layer_ids);
    }
}
