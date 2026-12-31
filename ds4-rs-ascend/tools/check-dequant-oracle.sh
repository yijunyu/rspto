#!/usr/bin/env bash
# check-dequant-oracle.sh — prove ds4-rs-ascend's GGUF dequantisers agree with
# ggml's own, on the REAL checkpoint bytes.
#
# NOT a GitHub CI check: it needs a built llama.cpp (for libggml-base, which
# exports dequantize_row_*) and the checkpoints themselves, which are 100+ GB.
#
# Why ggml and not `ds4_engine`: the two copies of these dequantisers in this
# repository are the same code, so comparing them proves only that they are the
# same code. ggml is the DEFINITION of Q2_K / IQ1_S / Q4_K / Q8_0 / MXFP4, and
# it is a different implementation.
#
# What it compares, per case:
#   * the first, middle and last block of a real tensor, and
#   * a contiguous run of RUN_BLOCKS blocks from the start.
#
# The run matters separately: a single block cannot catch a wrong block STRIDE,
# because the oracle is handed exactly the bytes this engine chose. Back-to-back
# blocks are what a stride bug breaks.
#
# THE TYPE IS READ FROM THE FILE, never declared here. A declared type that
# disagrees with the file does not fail the comparison — it tells the oracle to
# read a Q2_K buffer as q8_0, which runs past the end of an 84-byte block.
# Deriving it from the tensor table means the oracle is always handed the reader
# for the type the file actually stores.
#
# Usage:
#   LLAMA_DIR=/path/to/llama.cpp \
#   DS4_GGUF=/path/DeepSeek-V4-Flash-MXFP4-00001-of-00002.gguf \
#   GLM_GGUF=/path/GLM-5.3-Flash-Q2_K_S-00001-of-00002.gguf \
#   K3_GGUF=/path/Kimi-K3-IQ1_S-00001-of-00094.gguf \
#     bash tools/check-dequant-oracle.sh
#
# A model whose variable is unset is SKIPPED — loudly. The script exits 2 if
# nothing ran, so it cannot pass by doing nothing, and 1 if any case differs.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUN_BLOCKS="${RUN_BLOCKS:-4096}"

if [[ -z "${LLAMA_DIR:-}" ]]; then
    echo "FAIL: set LLAMA_DIR to a BUILT llama.cpp tree (it needs build/bin/libggml-base.so)." >&2
    exit 1
fi
LIBDIR="$LLAMA_DIR/build/bin"
if [[ ! -f "$LIBDIR/libggml-base.so" ]]; then
    echo "FAIL: $LIBDIR/libggml-base.so not found — build llama.cpp first." >&2
    exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/dequant-oracle.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

echo "==> building the engine's block dumper"
cargo build -q -p engine_core --example dequant_blocks
DUMP="$REPO_ROOT/target/debug/examples/dequant_blocks"
[[ -x "$DUMP" ]] || { echo "FAIL: $DUMP not built" >&2; exit 1; }

echo "==> building the ggml oracle"
cc -O2 -o "$WORK/oracle" tools/dequant_oracle.c \
   -L"$LIBDIR" -lggml-base -Wl,-rpath,"$LIBDIR"

# label | gguf-variable | tensor
CASES=(
    "ds4-gate  DS4_GGUF  blk.1.ffn_gate_exps.weight"
    "ds4-embd  DS4_GGUF  token_embd.weight"
    "glm-gate  GLM_GGUF  blk.10.ffn_gate_exps.weight"
    "glm-down  GLM_GGUF  blk.30.ffn_down_exps.weight"
    "glm-embd  GLM_GGUF  token_embd.weight"
    "k3-gate   K3_GGUF   blk.1.ffn_gate_exps.weight"
    "k3-down   K3_GGUF   blk.50.ffn_down_exps.weight"
    "k3-embd   K3_GGUF   token_embd.weight"
)

# The engine's GgmlType name -> the symbol ggml exports.
oracle_fn() {
    case "$1" in
        Q2_K)  echo q2_K ;;
        IQ1_S) echo iq1_s ;;
        Q4_K)  echo q4_K ;;
        Q8_0)  echo q8_0 ;;
        MXFP4) echo mxfp4 ;;
        *)     echo "" ;;
    esac
}

ran=0
skipped=()
for c in "${CASES[@]}"; do
    read -r label var tensor <<<"$c"
    gguf="${!var:-}"
    if [[ -z "$gguf" ]]; then
        skipped+=("$label ($var unset)")
        continue
    fi
    if [[ ! -f "$gguf" ]]; then
        echo "FAIL: $label: $var=$gguf does not exist" >&2
        exit 1
    fi
    out="$WORK/$label"
    "$DUMP" "$gguf" "$tensor" "$out" "$RUN_BLOCKS" > "$WORK/$label.txt"

    type_line="$(grep -m1 '^type' "$WORK/$label.txt" || true)"
    if [[ -z "$type_line" ]]; then
        echo "FAIL: $label: the dumper produced no type line:" >&2
        cat "$WORK/$label.txt" >&2
        exit 1
    fi
    # `type        Q2_K  (block 256 weights / 84 bytes)`
    engine_type="$(sed -n 's/^type *\([A-Za-z0-9_]*\).*/\1/p' <<<"$type_line")"
    block_nw="$(sed -n 's/.*block \([0-9]\+\) weights.*/\1/p' <<<"$type_line")"
    block_ts="$(sed -n 's|.*/ \([0-9]\+\) bytes).*|\1|p' <<<"$type_line")"
    fn="$(oracle_fn "$engine_type")"
    if [[ -z "$fn" ]]; then
        echo "FAIL: $label: no ggml oracle for engine type $engine_type" >&2
        exit 1
    fi
    if [[ -z "$block_nw" || -z "$block_ts" ]]; then
        echo "FAIL: $label: cannot parse block geometry from: $type_line" >&2
        exit 1
    fi

    for which in first mid last run; do
        raw="$out.$which.raw"
        [[ -f "$raw" ]] || continue
        # Weights in this dump, from its own byte count, so the `run` case needs
        # no special casing and a short read cannot masquerade as a full one.
        nbytes=$(stat -c %s "$raw" 2>/dev/null || stat -f %z "$raw")
        "$WORK/oracle" "$fn" "$raw" "$((nbytes / block_ts * block_nw))" \
            "$out.$which.oracle.f32"
    done
    echo "  $label: $tensor as $engine_type ($block_nw weights / $block_ts B)"
    ran=$((ran + 1))
done

if [[ "$ran" -eq 0 ]]; then
    echo "SKIPPED: no checkpoint was reachable (${skipped[*]:-none configured})." >&2
    echo "         Set DS4_GGUF / GLM_GGUF / K3_GGUF to the first shard of each." >&2
    exit 2
fi
for s in "${skipped[@]:-}"; do
    [[ -n "$s" ]] && echo "SKIPPED: $s"
done

echo
# Not `exec`: that would skip the EXIT trap and leave the temp dir behind.
python3 tools/compare-dequant-f32.py "$WORK"
