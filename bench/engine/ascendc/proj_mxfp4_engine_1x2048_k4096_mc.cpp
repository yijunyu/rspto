#include "kernel_operator.h"

// NATIVE MXFP4 matvec: out[1x2048] = w[R=2048][K=4096] . x[4096], with w in the GGUF's OWN layout.
//
// One row is K/32 = 128 blocks of 17 bytes: one e8m0 scale byte, then 16 bytes of nibbles where
// `qs[j] & 0xF` is element j and `qs[j] >> 4` is element j + 16 (GGML's MXFP4 order -- reading the
// nibbles as consecutive pairs decodes every block into noise).
//
// TWO TOOLCHAIN FACTS, both established by measurement on this part, and both load-bearing:
//
//  1. The E2M1 code table MUST live in UB. A `static const float TAB[16]` indexed by a RUNTIME
//     value returns garbage on device (constant indices read fine: TAB[5] echoed 3.0, TAB[15] -6.0,
//     while TAB[q & 0xF] returned 1e-27). Every decoded weight was a denormal, which is why four
//     earlier builds produced plausible-looking but uncorrelated outputs.
//  2. Once the table is in UB, the row can be decoded from a DMA'd UB copy: the earlier "scalar
//     reads of a DMA'd buffer are unordered" reading was the table bug wearing a different hat.
//     x and the row are copied once per launch / once per row and read scalar-side after an
//     MTE2_V wait.
//
// Multi-core: rows are partitioned across AI cores by GetBlockIdx/GetBlockNum.

class Kernel_proj_mxfp4_engine_1x2048_k4096_mc {
public:
    __aicore__ inline Kernel_proj_mxfp4_engine_1x2048_k4096_mc() {}

    __aicore__ inline void Init(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2) {
        gm0Tensor.SetGlobalBuffer((__gm__ float*)gm0, 16777216);  // x   [K]
        gm1Tensor.SetGlobalBuffer((__gm__ int8_t*)gm1, 16777216); // w   [R][K/32*17]
        gm2Tensor.SetGlobalBuffer((__gm__ float*)gm2, 16777216);  // out [R]
        pipe.InitBuffer(tbuf_x, 16384);   // f32 x (K floats)
        pipe.InitBuffer(tbuf_raw, 34816); // BAND rows of 2176 bytes each
        pipe.InitBuffer(tbuf_tab, 64);    // the 16 E2M1 code points, dynamically addressable
        pipe.InitBuffer(tbuf_o, 8192);    // this core's outputs (up to 2048 floats)
    }

    __aicore__ inline void Process() {
        AscendC::LocalTensor<float> buf_x = tbuf_x.Get<float>();
        AscendC::LocalTensor<int8_t> buf_raw = tbuf_raw.Get<int8_t>();
        AscendC::LocalTensor<float> tab = tbuf_tab.Get<float>();
        AscendC::LocalTensor<float> buf_o = tbuf_o.Get<float>();

        const int32_t N_OUT = 2048;
        const int32_t K = 4096;
        const int32_t NB = K / 32;   // 128 blocks per row
        const int32_t ROW = NB * 17; // 2176 bytes per row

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

        // BANDED copy: BAND rows per DataCopy. One row per copy cost 43 DMA setups and flag
        // pairs per core per launch and measured 14.3 s/token; batching amortises the handshake,
        // which is what dominates at this size.
        const int32_t BAND = 16;
        for (int32_t b = 0; b < my_rows; b += BAND) {
            const int32_t n = (my_rows - b < BAND) ? (my_rows - b) : BAND;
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

extern "C" __global__ __aicore__ void proj_mxfp4_engine_1x2048_k4096_mc(GM_ADDR gm0, GM_ADDR gm1,
                                                                       GM_ADDR gm2) {
    Kernel_proj_mxfp4_engine_1x2048_k4096_mc op;
    op.Init(gm0, gm1, gm2);
    op.Process();
}

extern "C" void proj_mxfp4_engine_1x2048_k4096_mc_do(uint32_t blockDim, void *stream, uint8_t *gm0,
                                                     uint8_t *gm1, uint8_t *gm2) {
    proj_mxfp4_engine_1x2048_k4096_mc<<<blockDim, nullptr, stream>>>(gm0, gm1, gm2);
}
