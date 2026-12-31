/*
 * Kimi-K3's KDA projections at the CHECKPOINT'S OWN shapes: the corpus rows are 8192 x 7168 (64 heads
 * x 128), while the published checkpoint's kda_q is 12288 rows (96 heads x 128). Every projection in
 * the KDA runtime profile is one of these two matvecs:
 *
 *   k3_kda_big : (rows 12288, k 7168)   -- q, k, v and the direct output gate
 *   k3_kda_o   : (rows  7168, k 12288)  -- the output projection
 *
 * w8a8 layout, the same as the corpus kernels: out[r] = sum_c (codes[r*k+c] - offset[r]) * scale[r] * x[c].
 *
 * THE ROW AND THE ACTIVATION ARE STAGED IN UB. The first cut read every weight with a GM scalar load
 * (1.8M per block) and cost ~150 ms per projection; the win here is DataCopy into UB, then
 * SetValue/GetValue (UB-local) with a vector Mul + ReduceSum per 256-element block, the same shape
 * the engine's Q2_K per-row kernel uses.
 */

#include "kernel_operator.h"

using namespace AscendC;

namespace {

template <int32_t ROWS, int32_t K>
class Kernel_k3_kda_w8a8 {
    static constexpr int32_t CHUNK = 1024;
public:
    __aicore__ inline Kernel_k3_kda_w8a8() {}

    __aicore__ inline void Init(GM_ADDR gm_x, GM_ADDR gm_w, GM_ADDR gm_sc, GM_ADDR gm_off, GM_ADDR gm_y) {
        xTensor_.SetGlobalBuffer((__gm__ float*)gm_x, K);
        wTensor_.SetGlobalBuffer((__gm__ int8_t*)gm_w, (int64_t)ROWS * K);
        scTensor_.SetGlobalBuffer((__gm__ float*)gm_sc, ROWS);
        offTensor_.SetGlobalBuffer((__gm__ float*)gm_off, ROWS);
        yTensor_.SetGlobalBuffer((__gm__ float*)gm_y, ROWS);
        // CHUNKED OVER K: the whole-row buffers asked for 228 KB of UB at K = 12288 (the output
        // projection) against the 192 KB available, so that shape ran a scalar kernel at 477-804
        // ms per layer on the CPU. 1024 divides both 7168 and 12288; wrow/hf/wf/m/red are one
        // chunk each and only the activation is staged whole-K (48 KB at K = 12288).
        pipe_.InitBuffer(tbW_, CHUNK);
        pipe_.InitBuffer(tbX_, K * (int32_t)sizeof(float));
        pipe_.InitBuffer(tbV_, 256 * (int32_t)sizeof(float));
        pipe_.InitBuffer(tbM_, CHUNK * (int32_t)sizeof(float));
        pipe_.InitBuffer(tbS_, 256 * (int32_t)sizeof(float));
        pipe_.InitBuffer(tbF_, CHUNK * (int32_t)sizeof(float));
        pipe_.InitBuffer(tbH_, CHUNK * (int32_t)sizeof(half));
        pipe_.InitBuffer(tbR_, CHUNK * (int32_t)sizeof(float));
        pipe_.InitBuffer(tbY_, 512 * (int32_t)sizeof(float));
    }

    __aicore__ inline void Process() {
        LocalTensor<int8_t> wrow = tbW_.Get<int8_t>();
        LocalTensor<float> xv = tbX_.Get<float>();
        LocalTensor<float> wf = tbF_.Get<float>();
        LocalTensor<half> hf = tbH_.Get<half>();
        LocalTensor<float> m = tbM_.Get<float>();
        LocalTensor<float> s = tbS_.Get<float>();
        LocalTensor<float> red = tbR_.Get<float>();
        LocalTensor<float> yv = tbY_.Get<float>();

        const int32_t cores = AscendC::GetBlockNum();
        const int32_t core = AscendC::GetBlockIdx();
        const int32_t per = (ROWS + cores - 1) / cores;
        const int32_t start = core * per;
        int32_t end = start + per;
        if (end > ROWS) end = ROWS;
        if (start >= end) return;
        AscendC::DataCopy(xv, xTensor_, K);
        AscendC::PipeBarrier<PIPE_ALL>();

        int32_t done = 0;
        for (int32_t r = start; r < end; ++r) {
            const float sc = scTensor_.GetValue(r);
            const float of = offTensor_.GetValue(r);
            // WHOLE-ROW VECTOR CHAIN: DataCopy the int8 row, Cast to f32, subtract the per-channel
            // offset, scale, multiply by the activation, ReduceSum. The scalar SetValue/GetValue
            // loop this replaces dominated the profile at ~150-230 ms per projection.
            float acc = 0.0f;
            for (int32_t c0 = 0; c0 < K; c0 += CHUNK) {
                AscendC::DataCopy(wrow, wTensor_[r * K + c0], CHUNK);
                AscendC::PipeBarrier<PIPE_ALL>();
                // dav-c220 has no int8 -> f32 Cast; int8 -> half -> f32 is the supported pair.
                AscendC::Cast(hf, wrow, AscendC::RoundMode::CAST_NONE, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(wf, hf, AscendC::RoundMode::CAST_NONE, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Adds(wf, wf, -of, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Muls(wf, wf, sc, CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(m, wf, xv[c0], CHUNK);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum(s, m, red, CHUNK);
                AscendC::PipeBarrier<PIPE_ALL>();
                acc += s.GetValue(0);
            }
            yv.SetValue(done, acc);
            ++done;
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams sp{1, (uint32_t)(done * (int32_t)sizeof(float)), 0, 0, 0};
        AscendC::DataCopyPad(yTensor_[start], yv, sp);
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbW_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbX_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbV_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbF_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbH_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbM_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbS_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbR_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbY_;
    AscendC::GlobalTensor<int8_t> wTensor_;
    AscendC::GlobalTensor<float> xTensor_;
    AscendC::GlobalTensor<float> scTensor_;
    AscendC::GlobalTensor<float> offTensor_;
    AscendC::GlobalTensor<float> yTensor_;
};

} // namespace

extern "C" __global__ __aicore__ void k3_kda_big(GM_ADDR gm_x, GM_ADDR gm_w, GM_ADDR gm_sc, GM_ADDR gm_off, GM_ADDR gm_y) {
    Kernel_k3_kda_w8a8<12288, 7168> op;
    op.Init(gm_x, gm_w, gm_sc, gm_off, gm_y);
    op.Process();
}

extern "C" void k3_kda_big_do(uint32_t blockDim, void* stream, uint8_t* gm_x, uint8_t* gm_w, uint8_t* gm_sc, uint8_t* gm_off, uint8_t* gm_y) {
    k3_kda_big<<<blockDim, nullptr, stream>>>(gm_x, gm_w, gm_sc, gm_off, gm_y);
}

extern "C" __global__ __aicore__ void k3_kda_o(GM_ADDR gm_x, GM_ADDR gm_w, GM_ADDR gm_sc, GM_ADDR gm_off, GM_ADDR gm_y) {
    Kernel_k3_kda_w8a8<7168, 12288> op;
    op.Init(gm_x, gm_w, gm_sc, gm_off, gm_y);
    op.Process();
}

extern "C" void k3_kda_o_do(uint32_t blockDim, void* stream, uint8_t* gm_x, uint8_t* gm_w, uint8_t* gm_sc, uint8_t* gm_off, uint8_t* gm_y) {
    k3_kda_o<<<blockDim, nullptr, stream>>>(gm_x, gm_w, gm_sc, gm_off, gm_y);
}
