#include "kernel_operator.h"

#ifndef TILE_OUT_FILL
#define TILE_OUT_FILL 0
#endif

// Q8 matvec: out[1×8192] = w_q8[8192×4096] · x[4096] · scale[8192×4096]
// Used for GLM5.3 standard MHA Q/K/V projections (hidden=4096 → nh*hd=8192).
// 34 of 45 layers use standard MHA with this 4096→8192 shape.
class Kernel_proj_q8mv_engine_1x8192_k4096 {
public:
    __aicore__ inline Kernel_proj_q8mv_engine_1x8192_k4096() {}
    __aicore__ inline void Init(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2, GM_ADDR gm3) {
        gm0_raw = (uint64_t)(uintptr_t)gm0;
        gm1_raw = (uint64_t)(uintptr_t)gm1;
        gm2_raw = (uint64_t)(uintptr_t)gm2;
        gm3_raw = (uint64_t)(uintptr_t)gm3;
        // 8192*4096 = 33554432 elements for weight/scale planes.
        gm0Tensor.SetGlobalBuffer((__gm__ int8_t*)gm0, 33554432);
        gm1Tensor.SetGlobalBuffer((__gm__ float*)gm1, 33554432);
        gm2Tensor.SetGlobalBuffer((__gm__ float*)gm2, 33554432);
        gm3Tensor.SetGlobalBuffer((__gm__ float*)gm3, 33554432);
        // buf0: int8 codes for one row (k=4096 bytes)
        pipe.InitBuffer(tbuf0, 4096);
        // buf1: float x vector (k=4096 floats = 16384 bytes)
        pipe.InitBuffer(tbuf1, 16384);
        // buf2: float scales for one row (k=4096 floats = 16384 bytes)
        pipe.InitBuffer(tbuf2, 16384);
        // buf3: float scratch for elementwise ops (k=4096 floats = 16384 bytes)
        pipe.InitBuffer(tbuf3, 16384);
        // buf4: ReduceSum workspace
        pipe.InitBuffer(tbuf4, 16384);
        // buf5: scalar result of ReduceSum
        pipe.InitBuffer(tbuf5, 32);
        // buf6: half-precision cast intermediate (k=4096 halfs = 8192 bytes)
        pipe.InitBuffer(tbuf6, 8192);
        // buf7: float output accumulator (n=8192 floats = 32768 bytes)
        pipe.InitBuffer(tbuf7, 32768);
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
        int32_t __v0;
        int32_t __v1;
        int32_t __v2;
        int32_t __v3;
        __v0 = 1;
        __v1 = 4096;
        __v2 = 8192;
        __v3 = 0;
        { // tile_matvec_q8mv: out[r] = sum_k w8[r,k] * x[k] * s[r,k]
          // Synchronization: PipeBarrier<PIPE_ALL> between iterations instead of
          // SetFlag/WaitFlag event pairs. The event-flag approach deadlocks on
          // dav-c220-vec (910B2) when V_MTE2 and V_S flags are used in a loop.
          int __n = (__v2); int __k = (__v1);
          AscendC::DataCopy(buf1, gm2Tensor, __k);
          AscendC::PipeBarrier<PIPE_ALL>();
          for (int __i = 0; __i < __n; ++__i) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(buf0, gm0Tensor[__i * __k], __k);
            AscendC::DataCopy(buf2, gm1Tensor[__i * __k], __k);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(buf6, buf0, AscendC::RoundMode::CAST_NONE, __k);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(buf3, buf6, AscendC::RoundMode::CAST_NONE, __k);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(buf3, buf3, buf1, __k);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(buf3, buf3, buf2, __k);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum(buf5, buf3, buf4, __k);
            AscendC::PipeBarrier<PIPE_ALL>();
            buf7.SetValue(__i, buf5.GetValue(0));
          }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        { const uint32_t __sb = (uint32_t)(((__v0) * (__v2)) * sizeof(float));
          if (__sb % 32 == 0) { AscendC::DataCopy(gm3Tensor, buf7, ((__v0) * (__v2))); }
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

extern "C" __global__ __aicore__ void proj_q8mv_engine_1x8192_k4096(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2, GM_ADDR gm3) {
    Kernel_proj_q8mv_engine_1x8192_k4096 op;
    op.Init(gm0, gm1, gm2, gm3);
    op.Process();
}


extern "C" void proj_q8mv_engine_1x8192_k4096_do(uint32_t blockDim, void *stream, uint8_t *gm0, uint8_t *gm1, uint8_t *gm2, uint8_t *gm3) {
    proj_q8mv_engine_1x8192_k4096<<<blockDim, nullptr, stream>>>(gm0, gm1, gm2, gm3);
}
