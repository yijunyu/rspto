#include "kernel_operator.h"

// NATIVE MXFP4 matvec: out[1x4096] = w[R=4096][K=2048] . x[2048] in the GGUF's OWN block layout.
// The sibling of proj_mxfp4_engine_1x2048_k4096_mc -- see that file for the layout, the e8m0
// special cases and the two toolchain facts (the E2M1 table must be a UB tensor; the row is then
// decoded from its DMA'd UB copy). Only the extents differ: K/32 = 64 blocks, 1088 bytes per row.

class Kernel_proj_mxfp4_engine_1x4096_k2048_mc {
public:
    __aicore__ inline Kernel_proj_mxfp4_engine_1x4096_k2048_mc() {}

    __aicore__ inline void Init(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2) {
        gm0Tensor.SetGlobalBuffer((__gm__ float*)gm0, 16777216);  // x   [K]
        gm1Tensor.SetGlobalBuffer((__gm__ int8_t*)gm1, 16777216); // w   [R][K/32*17]
        gm2Tensor.SetGlobalBuffer((__gm__ float*)gm2, 16777216);  // out [R]
        pipe.InitBuffer(tbuf_x, 8192);    // f32 x (K floats)
        pipe.InitBuffer(tbuf_raw, 17408); // BAND rows of 1088 bytes each
        pipe.InitBuffer(tbuf_tab, 64);    // the 16 E2M1 code points, dynamically addressable
        pipe.InitBuffer(tbuf_o, 16384);   // this core's outputs (up to 4096 floats)
    }

    __aicore__ inline void Process() {
        AscendC::LocalTensor<float> buf_x = tbuf_x.Get<float>();
        AscendC::LocalTensor<int8_t> buf_raw = tbuf_raw.Get<int8_t>();
        AscendC::LocalTensor<float> tab = tbuf_tab.Get<float>();
        AscendC::LocalTensor<float> buf_o = tbuf_o.Get<float>();

        const int32_t N_OUT = 4096;
        const int32_t K = 2048;
        const int32_t NB = K / 32;   // 64 blocks per row
        const int32_t ROW = NB * 17; // 1088 bytes per row

        tab.SetValue(0, 0.0f);
        tab.SetValue(1, 0.5f);
        tab.SetValue(2, 1.0f);
        tab.SetValue(3, 1.5f);
        tab.SetValue(4, 2.0f);
        tab.SetValue(5, 3.0f);
        tab.SetValue(6, 4.0f);
        tab.SetValue(7, 6.0f);
        tab.SetValue(8, -0.0f);
        tab.SetValue(9, -0.5f);
        tab.SetValue(10, -1.0f);
        tab.SetValue(11, -1.5f);
        tab.SetValue(12, -2.0f);
        tab.SetValue(13, -3.0f);
        tab.SetValue(14, -4.0f);
        tab.SetValue(15, -6.0f);
        AscendC::PipeBarrier<PIPE_ALL>();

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

        // BANDED copy, for the reason the gate/up kernel records.
        const int32_t BAND = 16;
        for (int32_t b = 0; b < my_rows; b += BAND) {
            const int32_t n = (my_rows - b < BAND) ? (my_rows - b) : BAND;
            // 64 * 17 = 1088 bytes per row, a multiple of 32.
            AscendC::DataCopy(buf_raw, gm1Tensor[(int64_t)(start_row + b) * ROW], n * ROW);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t li = 0; li < n; ++li) {
                const int32_t row_base = li * ROW;
                float acc = 0.0f;
                for (int32_t g = 0; g < NB; ++g) {
                    union {
                        uint32_t u;
                        float f;
                    } sc;
                    const uint32_t e = (uint8_t)buf_raw.GetValue(row_base + g * 17);
                    sc.u = (e == 0u) ? 0x00400000u : ((e == 255u) ? 0u : (e << 23));
                    const float d = sc.f;
                    const int32_t base = g * 32;
                    for (int32_t j = 0; j < 16; ++j) {
                        const uint32_t q = (uint8_t)buf_raw.GetValue(row_base + g * 17 + 1 + j);
                        acc += d * tab.GetValue(q & 0x0Fu) * buf_x.GetValue(base + j);
                        acc += d * tab.GetValue(q >> 4) * buf_x.GetValue(base + 16 + j);
                    }
                }
                buf_o.SetValue(b + li, acc);
            }
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        const uint32_t out_bytes = (uint32_t)(my_rows * sizeof(float));
        if (out_bytes % 32 == 0) {
            AscendC::DataCopy(gm2Tensor[start_row], buf_o, my_rows);
        } else {
            AscendC::DataCopyExtParams sp{1, out_bytes, 0, 0, 0};
            AscendC::DataCopyPad(gm2Tensor[start_row], buf_o, sp);
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_x;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_raw;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_tab;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf_o;
    AscendC::GlobalTensor<float> gm0Tensor;
    AscendC::GlobalTensor<int8_t> gm1Tensor;
    AscendC::GlobalTensor<float> gm2Tensor;
};

extern "C" __global__ __aicore__ void proj_mxfp4_engine_1x4096_k2048_mc(GM_ADDR gm0, GM_ADDR gm1,
                                                                       GM_ADDR gm2) {
    Kernel_proj_mxfp4_engine_1x4096_k2048_mc op;
    op.Init(gm0, gm1, gm2);
    op.Process();
}

extern "C" void proj_mxfp4_engine_1x4096_k2048_mc_do(uint32_t blockDim, void *stream, uint8_t *gm0,
                                                     uint8_t *gm1, uint8_t *gm2) {
    proj_mxfp4_engine_1x4096_k2048_mc<<<blockDim, nullptr, stream>>>(gm0, gm1, gm2);
}
