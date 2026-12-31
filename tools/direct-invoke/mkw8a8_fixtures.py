#!/usr/bin/env python3
"""Fixtures for the engine w8a8 matvec socket: out[r] = sum_k x[k] * ((q[r,k] - off[r]) * sc[r]).

The w8a8 analogue of mkq8mv_fixtures.py. ORACLE 15 binds the harness buffers as
  a = x (MV_K floats)   b = int8 weight bytes   v = per-channel scale   s = per-channel offset
and scores a BACKWARD error, d / sum|terms|, because 128 to 5120 cancelling terms leave a near-zero
result with no meaningful relative error in f32.

    python3 mkw8a8_fixtures.py <rows> <cols> <N> [outdir]
    DS4_IN_DIR=<outdir> DS4_REF_FILE=<outdir>/ref.bin setup.sh <kernel> ... <N> 5 15 ...

WHY IT EXISTS. The harness own fill is deterministic and fine, but it is not the deployment data,
and a kernel verified only against it has been verified against ramps. The q8mv rows carry the same
note for the same reason. N must be at least rows*cols/4, since the b buffer holds the int8 bytes
inside float storage."""
import os
import sys

import numpy as np

rows = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
cols = int(sys.argv[2]) if len(sys.argv) > 2 else 128
N = int(sys.argv[3]) if len(sys.argv) > 3 else rows * cols
outdir = sys.argv[4] if len(sys.argv) > 4 else "/tmp/w8f"

need = rows * cols // 4 + 1
if N < need:
    raise SystemExit("N=%d is too small: b holds %d*%d int8 in float storage, so N >= %d" % (N, rows, cols, need))

rng = np.random.default_rng(11)
q = rng.integers(-127, 128, size=rows * cols, dtype=np.int8)      # real int8 range
sc = (rng.random(rows, dtype=np.float32) * 0.004 + 0.001).astype(np.float32)
off = rng.integers(-8, 9, size=rows).astype(np.float32)           # integral offsets, as deployed
x = (rng.random(cols, dtype=np.float32) * 2.0 - 1.0).astype(np.float32)

a = np.zeros(N, dtype=np.float32); a[:cols] = x
b = np.zeros(N, dtype=np.float32); b.view(np.int8)[: q.size] = q
v = np.zeros(N, dtype=np.float32); v[:rows] = sc
s = np.zeros(N, dtype=np.float32); s[:rows] = off

Q = q.astype(np.float64).reshape(rows, cols)
out = ((Q - off.astype(np.float64)[:, None]) * sc.astype(np.float64)[:, None]) @ x.astype(np.float64)
ref = np.zeros(N, dtype=np.float32); ref[:rows] = out.astype(np.float32)

os.makedirs(outdir, exist_ok=True)
for name, arr in (("a.bin", a), ("b.bin", b), ("v.bin", v), ("s.bin", s), ("ref.bin", ref)):
    arr.tofile(os.path.join(outdir, name))

# The reference own magnitude, printed so a reader can tell a ZERO ERROR from a zero reference --
# the distinction a round-267 caveat got wrong about these very shapes.
print("rows=%d cols=%d N=%d dir=%s  |out| rms=%.6e min=%.6e max=%.6e" % (
    rows, cols, N, outdir, float(np.sqrt((out ** 2).mean())),
    float(np.abs(out).min()), float(np.abs(out).max())))
