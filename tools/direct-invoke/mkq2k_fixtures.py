"""Fixtures for the Q2_K device-decode matvec: out[r] = sum_k dequant_q2_K(W[r,k]) * x[k].

Written to /tmp/q2kf, sized to the harness per-buffer allocation (N floats), so that
  DS4_IN_DIR=/tmp/q2kf DS4_REF_FILE=/tmp/q2kf/ref.bin setup.sh <kernel> ... <N> 3 ...
verifies the kernel against an f64 reference built from the SAME bytes. The harness own
ramps cannot be used here: a block_q2_K is a PACKED 84-byte record (scales[16] | qs[64] |
d(f16) @80 | dmin(f16) @82), and a float ramp reinterpreted as those bytes produces scale
nibbles and 2-bit codes with no relation to anything, so a disagreement would not be
attributable to the kernel.

The packing and the reference BOTH follow ggml canonical dequantise loop -- the
`n += 128` / `shift += 2` / `is++` form -- deliberately, and NOT the (plane, group) form the
emitted kernel uses. The two are reindexings of each other, so agreement is evidence about
the kernel index arithmetic rather than a restatement of it.
"""
import os
import sys
import numpy as np

rows = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
cols = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
N = int(sys.argv[3]) if len(sys.argv) > 3 else 4300000
assert cols % 256 == 0, "block_q2_K is 256 elements; cols must be a multiple of 256"
nb = cols // 256

rng = np.random.default_rng(11)

# Each block: 16 scale bytes (low nibble = scale index, high nibble = min index),
# 64 qs bytes (four 2-bit codes each), then d and dmin as f16.
scales = rng.integers(0, 256, size=(rows, nb, 16), dtype=np.uint8)
qs = rng.integers(0, 256, size=(rows, nb, 64), dtype=np.uint8)
d = (rng.random((rows, nb), dtype=np.float32) * 0.02 + 0.002).astype(np.float16)
dmin = (rng.random((rows, nb), dtype=np.float32) * 0.01 + 0.001).astype(np.float16)

blocks = np.zeros((rows, nb, 84), dtype=np.uint8)
blocks[:, :, 0:16] = scales
blocks[:, :, 16:80] = qs
blocks[:, :, 80:82] = d.view(np.uint8).reshape(rows, nb, 2)
blocks[:, :, 82:84] = dmin.view(np.uint8).reshape(rows, nb, 2)

x = (rng.random(cols, dtype=np.float32) * 2.0 - 1.0).astype(np.float32)


def dequant_block(sc, q, dd, dm):
    """ggml canonical loop, in f64. One block, output written sequentially."""
    y = np.empty(256, dtype=np.float64)
    out = 0
    is_ = 0
    for n in range(0, 256, 128):
        qp = q[(n // 128) * 32:]
        shift = 0
        for _j in range(4):
            s0 = int(sc[is_]); is_ += 1
            dl = dd * (s0 & 0xF)
            ml = dm * (s0 >> 4)
            for l in range(16):
                y[out] = dl * ((int(qp[l]) >> shift) & 3) - ml
                out += 1
            s1 = int(sc[is_]); is_ += 1
            dl = dd * (s1 & 0xF)
            ml = dm * (s1 >> 4)
            for l in range(16):
                y[out] = dl * ((int(qp[l + 16]) >> shift) & 3) - ml
                out += 1
            shift += 2
    return y


xd = x.astype(np.float64)
out = np.zeros(rows, dtype=np.float64)
for r in range(rows):
    acc = 0.0
    for b in range(nb):
        y = dequant_block(scales[r, b], qs[r, b], float(d[r, b]), float(dmin[r, b]))
        acc += float(np.dot(y, xd[b * 256:(b + 1) * 256]))
    out[r] = acc

wbuf = np.zeros(N, dtype=np.float32)
flat = blocks.reshape(-1)
assert flat.size <= wbuf.nbytes, f"weight is {flat.size} B, buffer holds {wbuf.nbytes} B"
wbuf.view(np.uint8)[:flat.size] = flat
v = np.zeros(N, dtype=np.float32); v[:cols] = x
ref = np.zeros(N, dtype=np.float32); ref[:rows] = out.astype(np.float32)

# The output directory is overridable so a second harness can keep its own fixtures
# without overwriting an earlier round's: /tmp/q2kf stays the default, so every existing
# invocation is byte-for-byte unchanged.
out_dir = os.environ.get("Q2K_FIXTURE_DIR", "/tmp/q2kf")
os.makedirs(out_dir, exist_ok=True)
for name, arr in (("a.bin", wbuf), ("v.bin", v), ("ref.bin", ref)):
    arr.tofile(os.path.join(out_dir, name))
# The raw blocks too, so an off-device per-element check needs no rerun of the oracle.
blocks.tofile(os.path.join(out_dir, "blocks.raw"))
# The f64 oracle UNROUNDED, one value per row. ref.bin above is padded to N floats for the
# shared harness's fixed per-buffer allocation; a driver that knows its own row count wants
# the reference at the precision the oracle computed it, and f32 rounding is 6e-8 relative
# -- the same order as the error a stage bisect must resolve.
out.tofile(os.path.join(out_dir, "ref64.bin"))
print(f"rows={rows} cols={cols} nb={nb} N={N}  |out| rms={np.sqrt((out ** 2).mean()):.6e}  "
      f"max|.|={np.abs(out).max():.6e}")
