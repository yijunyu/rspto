#include "kernel_operator.h"

#ifndef TILE_OUT_FILL
#define TILE_OUT_FILL 0
#endif

// Q8 matvec: out[1×4096] = w_q8[4096×12288] · x[12288] · scale[4096×12288]
// Used for GLM5.3 dense FFN down projection (12288→4096).
// K=12288 exceeds UB capacity at full width, so we tile along K in 3 chunks of 4096.
class Kernel_proj_q8mv_engine_1x4096_k12288 {
public:
    __aicore__ inline Kernel_proj_q8mv_engine_1x4096_k12288() {}
    __aicore__ inline void Init(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2, GM_ADDR gm3) {
        gm0_raw = (uint64_t)(uintptr_t)gm0;
        gm1_raw = (uint64_t)(uintptr_t)gm1;
        gm2_raw = (uint64_t)(uintptr_t)gm2;
        gm3_raw = (uint64_t)(uintptr_t)gm3;
        gm0Tensor.SetGlobalBuffer((__gm__ int8_t*)gm0, 50331648);
        gm1Tensor.SetGlobalBuffer((__gm__ float*)gm1, 50331648);
        gm2Tensor.SetGlobalBuffer((__gm__ float*)gm2, 50331648);
        gm3Tensor.SetGlobalBuffer((__gm__ float*)gm3, 50331648);
        // All working buffers sized for K_TILE=4096.
        pipe.InitBuffer(tbuf0, 4096);      // int8 codes chunk (4096 bytes)
        pipe.InitBuffer(tbuf1, 16384);     // float x chunk (4096 floats)
        pipe.InitBuffer(tbuf2, 16384);     // float scales chunk (4096 floats)
        pipe.InitBuffer(tbuf3, 16384);     // float scratch (4096 floats)
        pipe.InitBuffer(tbuf4, 16384);     // ReduceSum workspace
        pipe.InitBuffer(tbuf5, 32);        // scalar result
        pipe.InitBuffer(tbuf6, 8192);      // half cast intermediate (4096 halfs)
        pipe.InitBuffer(tbuf7, 16384);     // float output (4096 floats)
    }
    __aicore__ inline void Process() {
        AscendC::LocalTensor<int8_t> buf0 = tbuf0.Get<int8_t>();
        AscendC::LocalTensor<float> buf1 = tbuf1.Get<float>();
        AscendC::LocalTensor<float> buf2 = tbuf2.Get<float>();
        AscendC::LocalTensor<float> buf3 = tbuf3.Get<float>();
        AscendC::LocalTensor<float> buf4 = tbuf4.Get<float>();
        AscendC::LocalTensor<float> buf5 = tbuf5.Get<float>();
        AscendC::LocalTensor<half> buf6 = tbuf6.Get<half>();
        AscendC::LocalTensor<float> buf7 = tbuf7.Get<float>();

        const int32_t K_FULL = 12288;
        const int32_t K_TILE = 4096;
        const int32_t N_TILES = 3;        // 12288 / 4096
        const int32_t N_OUT = 4096;

        // Zero the output accumulator.
        AscendC::Duplicate(buf7, 0.0f, N_OUT);
        AscendC::PipeBarrier<PIPE_V>();

        for (int32_t __t = 0; __t < N_TILES; ++__t) {
            int32_t k_off = __t * K_TILE;

            // Load x chunk: gm2[k_off .. k_off + K_TILE]
            AscendC::DataCopy(buf1, gm2Tensor[k_off], K_TILE);
            AscendC::PipeBarrier<PIPE_ALL>();

            for (int32_t __i = 0; __i < N_OUT; ++__i) {
                AscendC::PipeBarrier<PIPE_ALL>();
                // codes row i, chunk t: gm0[i * K_FULL + k_off]
                AscendC::DataCopy(buf0, gm0Tensor[__i * K_FULL + k_off], K_TILE);
                // scales row i, chunk t: gm1[i * K_FULL + k_off]
                AscendC::DataCopy(buf2, gm1Tensor[__i * K_FULL + k_off], K_TILE);
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
                AscendC::Cast(buf6, buf0, AscendC::RoundMode::CAST_NONE, K_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Cast(buf3, buf6, AscendC::RoundMode::CAST_NONE, K_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(buf3, buf3, buf1, K_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::Mul(buf3, buf3, buf2, K_TILE);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum(buf5, buf3, buf4, K_TILE);
                AscendC::PipeBarrier<PIPE_ALL>();
                // Accumulate partial sum into output.
                float partial = buf5.GetValue(0);
                float prev = buf7.GetValue(__i);
                buf7.SetValue(__i, prev + partial);
            }
        }

        AscendC::PipeBarrier<PIPE_ALL>();
        { const uint32_t __sb = (uint32_t)(N_OUT * sizeof(float));
          if (__sb % 32 == 0) { AscendC::DataCopy(gm3Tensor, buf7, N_OUT); }
          else { AscendC::DataCopyExtParams __sp{1, __sb, 0, 0, 0};
                 AscendC::DataCopyPad(gm3Tensor, buf7, __sp); } }
        return;
    }
private:
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf1;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf2;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf3;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf4;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf5;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf6;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf7;
    AscendC::GlobalTensor<int8_t> gm0Tensor;
    uint64_t gm0_raw;
    AscendC::GlobalTensor<float> gm1Tensor;
    uint64_t gm1_raw;
    AscendC::GlobalTensor<float> gm2Tensor;
    uint64_t gm2_raw;
    AscendC::GlobalTensor<float> gm3Tensor;
    uint64_t gm3_raw;
};

extern "C" __global__ __aicore__ void proj_q8mv_engine_1x4096_k12288(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2, GM_ADDR gm3) {
    Kernel_proj_q8mv_engine_1x4096_k12288 op;
    op.Init(gm0, gm1, gm2, gm3);
    op.Process();
}


extern "C" void proj_q8mv_engine_1x4096_k12288_do(uint32_t blockDim, void *stream, uint8_t *gm0, uint8_t *gm1, uint8_t *gm2, uint8_t *gm3) {
    proj_q8mv_engine_1x4096_k12288<<<blockDim, nullptr, stream>>>(gm0, gm1, gm2, gm3);
}
