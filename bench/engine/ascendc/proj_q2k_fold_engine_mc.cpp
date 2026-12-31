/*
 * Device-side silu(gate)*up fold (round 357).
 *
 * The expert-batched FFN is three launches per (layer, gate+up/down) with ONE stream sync: gate+up
 * writes `gu` to GM, this kernel folds it into `mid` in place of the host readback+upload that used
 * to force an extra sync per layer, and the down kernel consumes `mid`.
 *
 *   gu:  [n][inter] gate, then [n][inter] up
 *   mid: [n][inter] = silu-(g) * u
 */
#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t INTER = 2048;

class Q2KFold {
public:
    __aicore__ inline void Init(GM_ADDR gu, GM_ADDR mid, GM_ADDR meta) {
        guT.SetGlobalBuffer((__gm__ float*)gu, 32 * INTER);
        midT.SetGlobalBuffer((__gm__ float*)mid, 32 * INTER);
        metaT.SetGlobalBuffer((__gm__ uint32_t*)meta, 2);
        pipe.InitBuffer(tb_g, 64 * 4);
        pipe.InitBuffer(tb_u, 64 * 4);
        pipe.InitBuffer(tb_t, 64 * 4);
    }

    __aicore__ inline void Process() {
        // MASK the flag bits out of meta[0]. The engine hands ONE meta word to all three
        // launches of the expert-batched chain -- gate+up, this fold, down -- and meta[0]
        // carries the projection kernel's flags in its top bits: VEC 0x20000000, WIDE
        // 0x10000000, TRACE 0x40000000, PROBE 0x08000000. Reading it raw put those bits
        // into the EXPERT COUNT: with DS4_Q2K_VEC=1 this loop ran to n = 536870920 and
        // guT[e * INTER + i] left the 32 * INTER extent from e >= 32. That is the same
        // defect shape as the batched kernel's round-396 root cause, in a different kernel.
        //
        // Round 400 also gave the fold launch its own meta word with no flag bits, so this
        // mask is defence in depth rather than the only guard -- which matters because the
        // LINKED fold binary is of unknown vintage (the manifest has marked this kernel
        // STALE, NEEDS A RE-LINK since round 396) and a source fix does not reach it.
        const int32_t n = (int32_t)(metaT.GetValue(0) & 0x07FFFFFFu);
        const int32_t cores = (int32_t)metaT.GetValue(1);
        const int32_t cid = (int32_t)GetBlockIdx();
        // 64-element chunks only: a DataCopy of an unaligned tail (INTER/cores is 102 with 20
        // cores) faults, and the resulting garbage surfaced as NaN router scores one layer later.
        const int32_t stride = cores * 64;
        auto g = tb_g.Get<float>();
        auto u = tb_u.Get<float>();
        auto t = tb_t.Get<float>();
        for (int32_t e = 0; e < n; ++e) {
            for (int32_t i = cid * 64; i < INTER; i += stride) {
                const int32_t cnt = 64;
                DataCopy(g, guT[e * INTER + i], cnt);
                DataCopy(u, guT[(n + e) * INTER + i], cnt);
                PipeBarrier<PIPE_ALL>();
                // silu(g) * u = g / (1 + exp(-g)) * u
                Muls(t, g, -1.0f, cnt);
                Exp(t, t, cnt);
                Adds(t, t, 1.0f, cnt);
                Div(t, g, t, cnt);
                Mul(t, t, u, cnt);
                PipeBarrier<PIPE_ALL>();
                DataCopy(midT[e * INTER + i], t, cnt);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    TPipe pipe;
    TBuf<TPosition::VECCALC> tb_g, tb_u, tb_t;
    GlobalTensor<float> guT, midT;
    GlobalTensor<uint32_t> metaT;
};

}  // namespace

extern "C" __global__ __aicore__ void proj_q2k_fold_engine_1x2048_mc(GM_ADDR gu, GM_ADDR mid,
                                                                     GM_ADDR meta) {
    Q2KFold op;
    op.Init(gu, mid, meta);
    op.Process();
}

extern "C" void proj_q2k_fold_engine_1x2048_mc_do(uint32_t blockDim, void* stream, uint8_t* gu,
                                                  uint8_t* mid, uint8_t* meta) {
    proj_q2k_fold_engine_1x2048_mc<<<blockDim, nullptr, stream>>>(gu, mid, meta);
}