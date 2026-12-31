#!/usr/bin/env bash
# Install the Rust arm's torch binding into a cann-recipes-infer checkout, so
# the recipe's own harness can call it.
#
# Idempotent: re-running it is a no-op. It touches exactly two files in the
# recipe tree -- a NEW .cpp in csrc/ (which setup.py picks up by glob) and one
# inserted `m.def` line in ops_def_registration.cpp. Nothing else is rewritten,
# because the 16 vendor reference arms share that extension and a broken build
# takes all of them down with it.
#
# Usage: install_rspto_binding.sh <path-to-cann-recipes-infer>
set -euo pipefail

RECIPE_ROOT="${1:?usage: install_rspto_binding.sh <path-to-cann-recipes-infer>}"
# The binding itself lives beside the kernel it binds, in the corpus. This
# script lives in tools/ because bench/ carries only corpus file types --
# tests/test_extension_contract.py pins that set, and `.sh` is not in it.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../bench/recipes/rust_ops" && pwd)"

CSRC="$RECIPE_ROOT/ops/ascendc/torch_ops_extension/custom_ops/csrc"
REG="$CSRC/ops_def_registration.cpp"
BINDING="npu_scatter_nd_update_rspto.cpp"

[ -d "$CSRC" ] || { echo "not a recipe checkout: $CSRC missing" >&2; exit 1; }
[ -f "$REG" ]  || { echo "registration file missing: $REG" >&2; exit 1; }

cp "$HERE/$BINDING" "$CSRC/$BINDING"
echo "installed $CSRC/$BINDING"

SCHEMA='    m.def("scatter_nd_update_rspto(Tensor(a!) var, Tensor indices, Tensor update) -> ()");'

if grep -qF 'scatter_nd_update_rspto(' "$REG"; then
    echo "schema already registered; nothing to do"
    exit 0
fi

# Anchor on the vendor arm's own schema line and insert immediately after it,
# so the two arms sit together and the insertion point is named by content
# rather than by line number. Require exactly one match: this file is shared,
# and rewriting the wrong line would break every operator in it.
ANCHOR='m.def("scatter_nd_update_asc(Tensor(a!) var, Tensor indices, Tensor update) -> ()");'
MATCHES=$(grep -cF "$ANCHOR" "$REG")
[ "$MATCHES" -eq 1 ] || { echo "anchor matched $MATCHES times, expected 1 -- refusing to edit" >&2; exit 1; }

cp "$REG" "$REG.rspto-backup"
python3 - "$REG" "$ANCHOR" "$SCHEMA" <<'PY'
import sys
path, anchor, schema = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
assert text.count(anchor) == 1, "anchor not unique"
idx = text.index(anchor) + len(anchor)
# The anchor's own line terminator still follows at text[idx:]; put the new
# line between them so nothing after the anchor moves or merges.
open(path, "w").write(text[:idx] + "\n" + schema + text[idx:])
PY
echo "registered schema in $REG (backup at $REG.rspto-backup)"
