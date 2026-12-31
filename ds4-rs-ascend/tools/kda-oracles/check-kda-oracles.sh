#!/usr/bin/env bash
# The KDA correctness oracles: llama.cpp's OWN ggml ops as the reference, with no model load.
#
# Round 463 established that the upstream build on disk cannot load GLM-5.3-Flash-Q2 -- it reads
# `attention.indexer.kpool` as a REQUIRED hyperparameter and the checkpoint carries
# `attention.indexer.pool_size` instead, so the load fails before touching a tensor. The token
# comparison that was the KDA half's binding item for fifteen rounds is therefore unavailable from
# this pair, and these oracles are the whole of the correctness evidence in its place.
#
# They had lived only in a session scratch directory, which a reboot clears. Four agreements that
# ten divergence fixes rest on were one cleanup away from being unreproducible.
#
#   kda_oracle    (round 454)  ggml_gated_delta_net_ext           -- the recurrence alone
#   l2_oracle     (round 455)  rms_norm + scale                   -- the FLA l2 norm identity
#   conv_oracle   (round 456)  ggml_ssm_conv                      -- tap order and layout
#   mla_oracle    (round 467)  mul_mat + soft_max_ext              -- MLA, absorbed vs key-side
#   mla_chain_oracle (r 476)   rms_norm + mul + mul_mat + soft_max  -- THE WHOLE MLA BLOCK, x to y.
#                              Round 467's takes q and latent as GIVEN inputs, so it begins
#                              downstream of every norm; this one puts the projections and all
#                              three RMS norms inside the compared region.
#   block_oracle  (round 465)  THE WHOLE CHAIN, composed from ggml's public ops in the order read
#                              off build_kda_layer: ssm_conv -> silu -> l2_norm(1e-6) on Q and K
#                              -> gated_delta_net_ext -> reshape -> rms_norm * o_norm
#                              -> * sigmoid(g2). The per-op oracles cannot see a COMPOSITION
#                              error by construction, and five of the ten divergences closed so
#                              far were in the order or placement of pieces.
#
# Usage:  LLAMA_CPP=/path/to/llama.cpp ./check-kda-oracles.sh
# Needs that tree CONFIGURED AND BUILT (its build/bin must hold libggml*); nothing else.
set -euo pipefail

U2="${LLAMA_CPP:-/Volumes/Data/llama.cpp-upstream}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

[ -d "$U2/ggml/include" ] || { echo "no ggml headers under $U2 -- set LLAMA_CPP"; exit 1; }
ls "$U2"/build/bin/libggml* >/dev/null 2>&1 || { echo "$U2 is not built (no build/bin/libggml*)"; exit 1; }

for f in kda_oracle l2_oracle conv_oracle block_oracle mla_oracle mla_chain_oracle; do
    clang++ -std=c++17 -O2 -I "$U2/ggml/include" -o "$OUT/$f" "$HERE/$f.cpp" \
        -L "$U2/build/bin" -lggml -lggml-base -lggml-cpu -Wl,-rpath,"$U2/build/bin"
done

CC="$REPO/ds4-rs-ascend/target/release/examples/kda_crosscheck"
[ -x "$CC" ] || (cd "$REPO/ds4-rs-ascend" && cargo build -p engine_core --release --example kda_crosscheck)

echo "== round 454: the recurrence =="
"$OUT/kda_oracle"  4 3 7  > "$OUT/gdn.txt";   GDN_CASES="$OUT/gdn.txt"    "$CC"
echo "== round 455: the FLA l2 norm =="
"$OUT/l2_oracle"   8      > "$OUT/l2.txt";    L2_CASES="$OUT/l2.txt"      "$CC"
echo "== round 456: the convolution =="
"$OUT/conv_oracle" 4 6    > "$OUT/conv.txt";  CONV_CASES="$OUT/conv.txt"  "$CC"

# The whole block, over shapes including GLM-5.3's real head_dim of 128, a single token, and a
# sixteen-token run where the recurrence accumulates most. Every case carries a NONZERO conv
# history, which is the only way round 453's carried state gets measured: with a zero history
# both sides agree trivially, since zero padding and an empty carry are the same numbers.
echo "== round 465: the whole block =="
worst=0
for shape in "4 2 3 11" "4 2 1 23" "8 3 5 31" "16 2 8 47" "128 2 4 59" "128 4 3 71" "64 8 6 83" "32 1 16 97"; do
    # shellcheck disable=SC2086
    "$OUT/block_oracle" $shape > "$OUT/block.txt"
    BLOCK_CASES="$OUT/block.txt" "$CC" | tail -1
done
# The MLA block, in upstream's ABSORBED form against our key-side form. Round 463 ruled out a
# token comparison for this half too, and the associativity between the two forms had been
# asserted since round 461 without ever being measured.
echo "== round 467: the MLA block, absorbed vs key-side =="
for shape in "4 6 2 4 13" "8 16 3 5 29" "16 32 4 6 41" "256 512 2 3 53" "2 5 1 8 67" "128 512 2 4 79"; do
    # shellcheck disable=SC2086
    "$OUT/mla_oracle" $shape > "$OUT/mla.txt"
    MLA_CASES="$OUT/mla.txt" "$CC" | tail -1
done
# The MLA block from the HIDDEN STATE to the output, so the three RMS norms and the four
# projections are inside the compared region. Round 467's oracle takes q and latent as GIVEN
# inputs and so begins downstream of all of them, which is why it could not see round 475's
# defect: the reference never applied attn_kv_a_norm, and on the real checkpoint the first MLA
# block's output was wrong by 10.6x. Validated by bypassing each norm in turn -- every one is
# caught at 4e-1 or worse against this oracle's own 7e-7 precision.
echo "== round 476: the MLA block, x to y =="
# The n = 1 case is here because round 477 RETIRED mla_1token, the separate one-token path, in
# favour of mla_n at a single token. Without this shape the one-token case would have lost its
# only coverage at the same moment the duplicate path went -- a cleanup that quietly checks less.
for shape in "8 5 6 2 4 3 13" "16 7 12 3 8 5 29" "32 16 24 4 6 1 17" "32 16 24 4 6 7 41" "64 32 64 2 16 9 53" "128 48 128 2 32 4 67" "4 3 5 1 2 11 79" "256 96 512 2 128 3 83"; do
    # shellcheck disable=SC2086
    "$OUT/mla_chain_oracle" $shape > "$OUT/mla2.txt"
    MLA2_CASES="$OUT/mla2.txt" "$CC" | tail -1
done
echo "ALL KDA AND MLA ORACLES AGREE"
