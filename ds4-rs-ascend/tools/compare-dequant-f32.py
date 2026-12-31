#!/usr/bin/env python3
"""Compare `<prefix>.f32` against `<prefix>.oracle.f32` for every dumped block.

usage: compare-dequant-f32.py <work-dir>

Exit 0 when every pair is numerically identical, 1 when any pair differs or is
missing, so the caller cannot read "nothing compared" as success.

+0.0 and -0.0 compare EQUAL. ggml writes -0.0 where the engine writes +0.0 for
the MXFP4 zero code point; that is a byte difference and not a dequantisation
difference, and folding it into the verdict would either hide a real mismatch
behind a "known" one or fail on a non-defect.

A LENGTH MISMATCH is always a failure: it means the two sides were not given the
same amount of input, which is the one thing that makes the comparison
meaningless rather than merely unequal.
"""
import glob
import os
import struct
import sys


def main():
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    work = sys.argv[1]

    rows = []
    for f in sorted(glob.glob(os.path.join(work, "*.f32"))):
        if f.endswith(".oracle.f32"):
            continue
        name = os.path.basename(f)[:-4]
        o = f[:-4] + ".oracle.f32"
        if not os.path.exists(o):
            rows.append((name, 0, 0, 0.0, "NO ORACLE OUTPUT"))
            continue
        a = open(f, "rb").read()
        b = open(o, "rb").read()
        if len(a) != len(b):
            rows.append((name, len(a) // 4, 0, 0.0,
                         "LENGTH MISMATCH %d vs %d bytes" % (len(a), len(b))))
            continue
        n = len(a) // 4
        if n == 0:
            rows.append((name, 0, 0, 0.0, "EMPTY"))
            continue
        x = struct.unpack("<%df" % n, a)
        y = struct.unpack("<%df" % n, b)
        bad = [i for i in range(n) if x[i] != y[i]]
        maxd = max((abs(x[i] - y[i]) for i in bad), default=0.0)
        rows.append((name, n, len(bad), maxd, "ok" if not bad else "DIFFERS"))

    if not rows:
        print("nothing was compared", file=sys.stderr)
        return 1

    w = max(len(r[0]) for r in rows)
    print("%-*s %9s %7s %10s  %s" % (w, "case", "weights", "differ", "max|d|", "verdict"))
    failed = 0
    for name, n, bad, maxd, verdict in rows:
        if verdict != "ok":
            failed += 1
        print("%-*s %9d %7d %10.3e  %s" % (w, name, n, bad, maxd, verdict))
    print()
    if failed:
        print("%d of %d comparisons DIFFER — the engine's dequantiser does not "
              "match ggml." % (failed, len(rows)))
        return 1
    print("all %d comparisons exact against ggml" % len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
