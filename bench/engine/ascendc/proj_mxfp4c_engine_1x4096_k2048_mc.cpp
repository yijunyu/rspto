#include "kernel_operator.h"

// VECTORISED NATIVE MXFP4 matvec on a CODE PLANE: out[1x4096] = w[4096][2048] . x[2048].
// The sibling of proj_mxfp4c_engine_1x2048_k4096_mc -- see that file for why the host deinterleaves
// the GGUF blocks into one code byte per element plus one f32 scale per 32-element block, and for
// the 64-lane Compare/Select decode. Only the extents differ: K/32 = 64 scales per row.

class Kernel_proj_mxfp4c_engine_1x4096_k2048_mc {
public:
    __aicore__ inline Kernel_proj_mxfp4c_engine_1x4096_k2048_mc() {}

    __aicore__ inline void Init(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2, GM_ADDR gm3) {
        gm0Tensor.SetGlobalBuffer((__gm__ float*)gm0, 16777216);  // x      [K]
        gm1Tensor.SetGlobalBuffer((__gm__ int8_t*)gm1, 16777216); // codes  [R][K]
        gm2Tensor.SetGlobalBuffer((__gm__ float*)gm2, 16777216);  // scales [R][K/32]
        gm3Tensor.SetGlobalBuffer((__gm__ float*)gm3, 16777216);  // out    [R]
        pipe.InitBuffer(tbuf_x, 8192);       // f32 x (K floats)
        pipe.InitBuffer(tbuf_codes, 16384);  // BAND rows of K code bytes
        pipe.InitBuffer(tbuf_scales, 2048);  // BAND rows of K/32 f32 scales
        pipe.InitBuffer(tbuf_o, 16384);      // this core's outputs
        pipe.InitBuffer(tbuf_half, 128);     // 64 half lanes
        pipe.InitBuffer(tbuf_cf, 256);       // 64 f32 lanes
        pipe.InitBuffer(tbuf_v, 256);        // 64 resolved values
        pipe.InitBuffer(tbuf_t, 256);        // scratch
        pipe.InitBuffer(tbuf_sc, 256);       // 64 broadcast scales
        pipe.InitBuffer(tbuf_acc, 256);      // 64-lane accumulator
        pipe.InitBuffer(tbuf_red, 256);      // ReduceSum workspace
        pipe.InitBuffer(tbuf_s, 32);         // one scalar result
        pipe.InitBuffer(tbuf_mask, 64);      // 64 uint8 compare masks
    }

    __aicore__ inline void Process() {
        AscendC::LocalTensor<float> buf_x = tbuf_x.Get<float>();
        AscendC::LocalTensor<int8_t> codes = tbuf_codes.Get<int8_t>();
        AscendC::LocalTensor<float> scales = tbuf_scales.Get<float>();
        AscendC::LocalTensor<float> buf_o = tbuf_o.Get<float>();
        AscendC::LocalTensor<half> half64 = tbuf_half.Get<half>();
        AscendC::LocalTensor<float> cf = tbuf_cf.Get<float>();
        AscendC::LocalTensor<float> v = tbuf_v.Get<float>();
        AscendC::LocalTensor<float> t = tbuf_t.Get<float>();
        AscendC::LocalTensor<float> sc = tbuf_sc.Get<float>();
        AscendC::LocalTensor<float> acc = tbuf_acc.Get<float>();
        AscendC::LocalTensor<float> red = tbuf_red.Get<float>();
        AscendC::LocalTensor<float> s = tbuf_s.Get<float>();
        AscendC::LocalTensor<uint8_t> mask = tbuf_mask.Get<uint8_t>();

        const int32_t N_OUT = 4096;
        const int32_t K = 2048;
        const int32_t NB = K / 32; // 64 scales per row

        const int32_t core_id = AscendC::GetBlockIdx();
        const int32_t num_cores = AscendC::GetBlockNum();
        const int32_t rows_per_core = (N_OUT + num_cores - 1) / num_cores;
        const int32_t start_row = core_id * rows_per_core;
        int32_t end_row = start_row + rows_per_core;
        if (end_row > N_OUT) end_row = N_OUT;
        const int32_t my_rows = end_row - start_row;
        if (my_rows <= 0) return;

        AscendC::DataCopy(buf_x, gm0Tensor, K);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        AscendC::PipeBarrier<PIPE_ALL>();

        const int32_t BAND = 8;
        for (int32_t b = 0; b < my_rows; b += BAND) {
            const int32_t n = (my_rows - b < BAND) ? (my_rows - b) : BAND;
            AscendC::DataCopy(codes, gm1Tensor[(int64_t)(start_row + b) * K], n * K);
            AscendC::DataCopy(scales, gm2Tensor[(int64_t)(start_row + b) * NB], n * NB);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t li = 0; li < n; ++li) {
                AscendC::Duplicate(acc, 0.0f, 64);
                AscendC::PipeBarrier<PIPE_V>();
                for (int32_t g = 0; g < K / 64; ++g) {
                    AscendC::Cast(half64, codes[li * K + g * 64], AscendC::RoundMode::CAST_NONE,
                                  64);
                    AscendC::Cast(cf, half64, AscendC::RoundMode::CAST_NONE, 64);
                    AscendC::Duplicate(v, 0.0f, 64);
#define MXFP4C_SEL(CODE, VALUE)                                                             \
    AscendC::Compares(mask, cf, (float)(CODE), AscendC::CMPMODE::NE, 64);                   \
    AscendC::Select(v, mask, v, (VALUE), AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, 64);
                    MXFP4C_SEL(0, 0.0f)
                    MXFP4C_SEL(1, 0.5f)
                    MXFP4C_SEL(2, 1.0f)
                    MXFP4C_SEL(3, 1.5f)
                    MXFP4C_SEL(4, 2.0f)
                    MXFP4C_SEL(5, 3.0f)
                    MXFP4C_SEL(6, 4.0f)
                    MXFP4C_SEL(7, 6.0f)
                    MXFP4C_SEL(8, -0.0f)
                    MXFP4C_SEL(9, -0.5f)
                    MXFP4C_SEL(10, -1.0f)
                    MXFP4C_SEL(11, -1.5f)
                    MXFP4C_SEL(12, -2.0f)
                    MXFP4C_SEL(13, -3.0f)
                    MXFP4C_SEL(14, -4.0f)
                    MXFP4C_SEL(15, -6.0f)
#undef MXFP4C_SEL
                    AscendC::Duplicate(sc, scales.GetValue(li * NB + 2 * g), 32);
                    AscendC::Duplicate(sc[32], scales.GetValue(li * NB + 2 * g + 1), 32);
                    AscendC::Mul(v, v, sc, 64);
                    AscendC::Mul(t, v, buf_x[g * 64], 64);
                    AscendC::Add(acc, acc, t, 64);
                }
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum(s, acc, red, 64);
                AscendC::PipeBarrier<PIPE_ALL>();
                buf_o.SetValue(b + li, s.GetValue(0));
            }
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        const uint32_t out_bytes = (uint32_t)(my_rows * sizeof(float));
        if (out_bytes % 32 == 0) {
            AscendC::DataCopy(gm3Tensor[start_row], buf_o, my_rows);
        } else {
            AscendC::DataCopyExtParams sp{1, out_bytes, 0, 0, 0};
            AscendC::DataCopyPad(gm3Tensor[start_row], buf_o, sp);
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_x;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_codes;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_scales;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_o;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_half;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_cf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_v;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_t;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_sc;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_acc;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_red;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_s;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_mask;
    AscendC::GlobalTensor<float> gm0Tensor;
    AscendC::GlobalTensor<int8_t> gm1Tensor;
    AscendC::GlobalTensor<float> gm2Tensor;
    AscendC::GlobalTensor<float> gm3Tensor;
};

extern "C" __global__ __aicore__ void proj_mxfp4c_engine_1x4096_k2048_mc(GM_ADDR gm0, GM_ADDR gm1,
                                                                        GM_ADDR gm2, GM_ADDR gm3) {
    Kernel_proj_mxfp4c_engine_1x4096_k2048_mc op;
    op.Init(gm0, gm1, gm2, gm3);
    op.Process();
}

extern "C" void proj_mxfp4c_engine_1x4096_k2048_mc_do(uint32_t blockDim, void *stream, uint8_t *gm0,
                                                      uint8_t *gm1, uint8_t *gm2, uint8_t *gm3) {
    proj_mxfp4c_engine_1x4096_k2048_mc<<<blockDim, nullptr, stream>>>(gm0, gm1, gm2, gm3);
}
