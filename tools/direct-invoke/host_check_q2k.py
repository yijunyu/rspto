"""Check an emitted Q2_K kernel against the f64 oracle WITHOUT a device.

The kernel cannot run on a host, but its body is scalar arithmetic over bytes plus a
handful of AscendC calls. This extracts the generated `Process()` body VERBATIM, wraps it
in host shims, compiles it natively and compares against the fixture oracle. Nothing is
transcribed by hand, so a disagreement is the KERNEL and not a copy of it.

The whole body is taken, not just the decode, so the STORE is covered too. That matters
once the arm partitions rows across cores: the partition and the store slicing are two
edits that must agree, and `--blocks N` runs the body N times with GetBlockIdx() = 0..N-1
into one output and compares the assembled result against the single-core run.

Why this exists: the device steps need a lease on a shared box, and an index-mapping
error in a 2-bit unpack is indistinguishable on device from a launch fault. This
separates them at compile speed.

What it CANNOT see, MEASURED rather than assumed: the shim's DataCopy is a memcpy of
exactly n elements, so the 32-BYTE BLOCK GRANULARITY is invisible to it. Removing the
round-to-8 from the arm's band arithmetic and re-running --blocks 48 still PASSES here,
while on hardware a band narrower than 8 returns exactly that many wrong values (the
w8a8 arm's measured failure). So this tool verifies the partition's INDEX arithmetic and
not its alignment, and the alignment rests on that device measurement alone.

By contrast the check does have teeth on the slicing itself: replacing the sliced store
with a whole-buffer one gives max_abs/plane_max = 1.0 at --blocks 48 and still passes at
--blocks 1. Nothing else about the device is visible either -- UB capacity, pipe hazards,
launch faults.

Metric: ABSOLUTE error (mae, max_abs) and max_abs normalised by the PLANE maximum.
A per-row relative error is meaningless here -- a Q2_K dot over k terms of order 1e-2
cancels to as little as 1e-4, so the per-row figure reports the cancellation and not
the kernel. It is printed anyway, with that row |ref|, so the cancellation is visible.

Usage:
    python3 mkq2k_fixtures.py <rows> <cols> <N>
    python3 host_check_q2k.py <emitted.cpp> <rows> <cols> [--blocks N] [--f64-control]

`--f64-control` widens ONLY the host accumulators to double. If the error collapses, the
residual is f32 accumulation width and none of it is the index arithmetic. That control
is what established the mapping was exact (round 386: mae 1.70e-6 f32 against 1.47e-7
f64 at 1x2048 k=4096, the f64 residual being f32 OUTPUT rounding alone).
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PROCESS = "void Process() {"

SHIM_HEAD = r"""
// The Process() body below is EMITTER OUTPUT, inserted verbatim by host_check_q2k.py.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#define __gm__
#define __aicore__
#define PIPE_ALL 0
#define PIPE_V 1
using half = _Float16;

static int HOST_BLOCK_NUM = 1;
static int HOST_BLOCK_IDX = 0;

template <typename T> struct Buf {
  T *p = nullptr;
  T GetValue(int i) const { return p[i]; }
  void SetValue(int i, T v) { p[i] = v; }
  Buf<T> operator[](long i) const { return Buf<T>{p + i}; }
};
struct TBufShim {
  std::vector<unsigned char> bytes;
  template <typename T> Buf<T> Get() { return Buf<T>{(T *)bytes.data()}; }
};
struct PipeShim {
  void InitBuffer(TBufShim &b, long nbytes) { b.bytes.assign((size_t)nbytes, 0); }
};
template <typename T> struct GmSlice { T *p; };
template <typename T> struct GmTensor {
  unsigned char *base = nullptr;
  unsigned char *GetPhyAddr() const { return base; }
  GmSlice<T> operator[](long i) const { return GmSlice<T>{(T *)base + i}; }
};
namespace AscendC {
template <typename T> using LocalTensor = Buf<T>;
template <int P> inline void PipeBarrier() {}
inline int GetBlockNum() { return HOST_BLOCK_NUM; }
inline int GetBlockIdx() { return HOST_BLOCK_IDX; }
template <typename T> inline void DataCopy(Buf<T> dst, GmSlice<T> src, long n) {
  std::memcpy(dst.p, src.p, (size_t)n * sizeof(T));
}
template <typename T> inline void DataCopy(GmSlice<T> dst, Buf<T> src, long n) {
  std::memcpy(dst.p, src.p, (size_t)n * sizeof(T));
}
}

static PipeShim pipe;
static TBufShim TBUFS[16];
#define tbuf0 TBUFS[0]
#define tbuf1 TBUFS[1]
#define tbuf2 TBUFS[2]
#define tbuf3 TBUFS[3]
static GmTensor<float> gm0Tensor, gm1Tensor, gm2Tensor, gm3Tensor;

static std::vector<uint8_t> slurp(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> v(n);
  if (fread(v.data(), 1, n, f) != (size_t)n) { fprintf(stderr, "short read\n"); exit(2); }
  fclose(f); return v;
}

static void Process() {
PROCESS_BODY_GOES_HERE
}

int main(int argc, char **argv) {
  const int rows = atoi(argv[1]);
  const int blocks = argc > 3 ? atoi(argv[3]) : 1;
  auto w = slurp("/tmp/q2kf/a.bin");
  auto xv = slurp("/tmp/q2kf/v.bin");
  auto rv = slurp("/tmp/q2kf/ref.bin");
  std::vector<float> y(rv.size() / sizeof(float), 0.0f);
  gm0Tensor.base = w.data();
  gm1Tensor.base = (unsigned char *)xv.data();
  gm2Tensor.base = (unsigned char *)y.data();
  HOST_BLOCK_NUM = blocks;
  for (int b = 0; b < blocks; ++b) {
    HOST_BLOCK_IDX = b;
    // The UB is PRIVATE PER CORE, so the shim re-initialises it (zeroed) before every
    // simulated core. Sharing one buffer across the loop would let a later core see an
    // earlier core's results, and an UNSLICED store would then still produce the right
    // answer -- the check would pass a kernel that is wrong on hardware. The generated
    // Init() is replayed here for that reason, not merely to size the buffers.
    INIT_BODY_GOES_HERE
    Process();
  }
  const float *ref = (const float *)rv.data();
  double sum = 0.0, worst_abs = 0.0, worst_rel = 0.0, scale = 0.0;
  int ia = -1, ir = -1;
  for (int i = 0; i < rows; ++i)
    if (std::fabs((double)ref[i]) > scale) scale = std::fabs((double)ref[i]);
  for (int i = 0; i < rows; ++i) {
    const double dd = std::fabs((double)y[i] - (double)ref[i]);
    sum += dd;
    if (dd > worst_abs) { worst_abs = dd; ia = i; }
    const double den = std::fabs((double)ref[i]) > 1e-30 ? std::fabs((double)ref[i]) : 1.0;
    if (dd / den > worst_rel) { worst_rel = dd / den; ir = i; }
  }
  printf("blocks=%d rows=%d mae=%.6e max_abs=%.6e (row %d) plane_max=%.6e "
         "max_abs/plane_max=%.6e | worst per-row rel=%.6e at row %d where |ref|=%.6e\n",
         blocks, rows, sum / rows, worst_abs, ia, scale, worst_abs / scale,
         worst_rel, ir, (double)std::fabs(ref[ir]));
  return (worst_abs / scale) < 1e-6 ? 0 : 1;
}
"""


def brace_body(text: str, anchor: str) -> str:
    """The `{ ... }` body following `anchor`, by brace matching."""
    start = text.find(anchor)
    if start < 0:
        sys.exit(f"no {anchor!r} in the input: this .cpp was not emitted by this emitter")
    open_brace = start + len(anchor) - 1
    depth = 0
    for i in range(open_brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace + 1:i]
    sys.exit("unbalanced braces after " + anchor)


def main() -> int:
    argv = sys.argv[1:]
    f64 = "--f64-control" in argv
    blocks = "1"
    if "--blocks" in argv:
        blocks = argv[argv.index("--blocks") + 1]
    args = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        if a == "--blocks":
            skip = True
            continue
        if a.startswith("--"):
            continue
        args.append(a)
    if len(args) != 3:
        sys.exit(__doc__)
    cpp, rows, cols = Path(args[0]), args[1], args[2]
    text = cpp.read_text(encoding="utf-8")
    body = brace_body(text, PROCESS)
    init = brace_body(text, "void Init(")
    # Only the InitBuffer calls are replayed: SetGlobalBuffer binds the real device
    # pointers, which the shim has already bound to the fixture arrays.
    init = "\n".join(l for l in init.splitlines() if "InitBuffer" in l)
    if f64:
        before = body
        body = body.replace("float __acc = 0.0f;", "double __acc = 0.0;")
        body = body.replace("float __bacc = 0.0f;", "double __bacc = 0.0;")
        if body == before:
            sys.exit("--f64-control matched no accumulator declaration: the arm was "
                     "renamed and this control would silently measure nothing")
    src_text = (SHIM_HEAD.replace("PROCESS_BODY_GOES_HERE", body)
                         .replace("INIT_BODY_GOES_HERE", init))
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "check.cpp"
        exe = Path(td) / "check"
        src.write_text(src_text, encoding="utf-8")
        cc = subprocess.run(["c++", "-std=c++17", "-O2", "-o", str(exe), str(src)])
        if cc.returncode != 0:
            (Path("/tmp") / "q2k_host_check_failed.cpp").write_text(src_text, encoding="utf-8")
            print("shim did not compile; source kept at /tmp/q2k_host_check_failed.cpp")
            return cc.returncode
        return subprocess.run([str(exe), rows, cols, blocks]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
