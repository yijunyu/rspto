#include "kernel_operator.h"

#ifndef TILE_OUT_FILL
#define TILE_OUT_FILL 0
#endif

class Kernel_proj_w8a8_engine_1x4096_k8192 {
public:
    __aicore__ inline Kernel_proj_w8a8_engine_1x4096_k8192() {}
    __aicore__ inline void Init(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2, GM_ADDR gm3, GM_ADDR gm4) {
        gm0_raw = (uint64_t)(uintptr_t)gm0;
        gm1_raw = (uint64_t)(uintptr_t)gm1;
        gm2_raw = (uint64_t)(uintptr_t)gm2;
        gm3_raw = (uint64_t)(uintptr_t)gm3;
        gm4_raw = (uint64_t)(uintptr_t)gm4;
        gm0Tensor.SetGlobalBuffer((__gm__ float*)gm0, 16777216);
        gm1Tensor.SetGlobalBuffer((__gm__ int8_t*)gm1, 16777216);
        gm2Tensor.SetGlobalBuffer((__gm__ float*)gm2, 16777216);
        gm3Tensor.SetGlobalBuffer((__gm__ float*)gm3, 16777216);
        gm4Tensor.SetGlobalBuffer((__gm__ float*)gm4, 16777216);
        pipe.InitBuffer(tbuf0, 16384);
        pipe.InitBuffer(tbuf1, 4096);
        pipe.InitBuffer(tbuf2, 8192);
        pipe.InitBuffer(tbuf3, 16384);
        pipe.InitBuffer(tbuf4, 16384);
        pipe.InitBuffer(tbuf5, 16384);
        pipe.InitBuffer(tbuf6, 16384);
        pipe.InitBuffer(tbuf7, 16384);
        pipe.InitBuffer(tbuf8, 16384);
        pipe.InitBuffer(tbuf9, 8192);
        pipe.InitBuffer(tbuf10, 8192);
    }
    __aicore__ inline void Process() {
        AscendC::LocalTensor<float> buf0 = tbuf0.Get<float>();
        AscendC::LocalTensor<int8_t> buf1 = tbuf1.Get<int8_t>();
        AscendC::LocalTensor<half> buf2 = tbuf2.Get<half>();
        AscendC::LocalTensor<float> buf3 = tbuf3.Get<float>();
        AscendC::LocalTensor<float> buf4 = tbuf4.Get<float>();
        AscendC::LocalTensor<float> buf5 = tbuf5.Get<float>();
        AscendC::LocalTensor<float> buf6 = tbuf6.Get<float>();
        AscendC::LocalTensor<float> buf7 = tbuf7.Get<float>();
        AscendC::LocalTensor<float> buf8 = tbuf8.Get<float>();
        AscendC::LocalTensor<float> buf9 = tbuf9.Get<float>();
        AscendC::LocalTensor<float> buf10 = tbuf10.Get<float>();
        int32_t __v0;
        int32_t __v1;
        int32_t __v2;
        int32_t __v3;
        __v0 = 1;
        __v1 = 8192;
        __v2 = 4096;
        __v3 = 0;
        { // tile_matvec_w8a8_gm: y[i] = sum_k a[k] * ((q - off[i]) * sc[i]), K CHUNKED
          int __n = (__v2); int __k = (__v1);
          const int __chunk = (4096);
          // SYNCHRONISATION: PipeBarrier<PIPE_ALL> where the V_MTE2 and V_S flag pairs used to be, the
          // same change as the banded arm above and for the same measured reason -- on 910B2 a V_MTE2 /
          // V_S flag loop deadlocks, and the only artefact in this family that has never hung is the one
          // hand-fixed to use barriers. Keeping the flags here would leave the CHUNKED arm, which is the
          // one the pinned model's gate/up projection takes (k = 5120 > 4096), hanging at about 15% of
          // launches while the banded arm was repaired.
          // The scale and offset planes are copied in a BAND at a time and read from tiles, which is
          // the banded arm's form. The direct GM scalar dereference this replaces
          //     const float __sc = ((__gm__ float *)gm..Tensor.GetPhyAddr())[__i];
          // was the only construct left that the banded arm does not use, and the banded arm completes
          // 80 of 80 where this one completed 19 of 20.
          const int __band = 2048;
          for (int __b = 0; __b < __n; __b += __band) {
          const int __nb = (__n - __b < __band) ? (__n - __b) : __band;
          AscendC::DataCopy(buf9, gm2Tensor[__b], __nb);
          AscendC::DataCopy(buf10, gm3Tensor[__b], __nb);
          AscendC::PipeBarrier<PIPE_ALL>();
          for (int __i = __b; __i < __b + __nb; ++__i) {
            const float __sc = buf9.GetValue(__i - __b);
            const float __off = buf10.GetValue(__i - __b);
            float __acc = 0.0f;
            for (int __k0 = 0; __k0 < __k; __k0 += __chunk) {
              int __kc = __k - __k0;
              if (__kc > __chunk) __kc = __chunk;
              // Orders the next chunk's DataCopy against this chunk's read of the int8 buffer -- the
              // dependency the V->MTE2 flag used to carry.
              AscendC::PipeBarrier<PIPE_ALL>();
              AscendC::DataCopy(buf0, gm0Tensor[__k0], __kc);
              AscendC::DataCopy(buf1, gm1Tensor[__i * __k + __k0], __kc);
              AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
              AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
              AscendC::Cast(buf2, buf1, AscendC::RoundMode::CAST_NONE, __kc);
              AscendC::PipeBarrier<PIPE_V>();
              AscendC::Cast(buf3, buf2, AscendC::RoundMode::CAST_NONE, __kc);
              AscendC::PipeBarrier<PIPE_V>();
              AscendC::Adds(buf4, buf3, -__off, __kc);
              AscendC::PipeBarrier<PIPE_V>();
              AscendC::Muls(buf3, buf4, __sc, __kc);
              AscendC::PipeBarrier<PIPE_V>();
              AscendC::Mul(buf5, buf0, buf3, __kc);
              AscendC::PipeBarrier<PIPE_V>();
              AscendC::ReduceSum(buf7, buf5, buf6, __kc);
              AscendC::PipeBarrier<PIPE_ALL>();
              __acc += buf7.GetValue(0);
            }
            buf8.SetValue(__i, __acc);
          }
          }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        { const uint32_t __sb = (uint32_t)(((__v0) * (__v2)) * sizeof(float));
          if (__sb % 32 == 0) { AscendC::DataCopy(gm4Tensor, buf8, ((__v0) * (__v2))); }
          else { AscendC::DataCopyExtParams __sp{1, __sb, 0, 0, 0};
                 AscendC::DataCopyPad(gm4Tensor, buf8, __sp); } }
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
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf8;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf9;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tbuf10;
    AscendC::GlobalTensor<float> gm0Tensor;
    uint64_t gm0_raw;
    AscendC::GlobalTensor<int8_t> gm1Tensor;
    uint64_t gm1_raw;
    AscendC::GlobalTensor<float> gm2Tensor;
    uint64_t gm2_raw;
    AscendC::GlobalTensor<float> gm3Tensor;
    uint64_t gm3_raw;
    AscendC::GlobalTensor<float> gm4Tensor;
    uint64_t gm4_raw;
};

extern "C" __global__ __aicore__ void proj_w8a8_engine_1x4096_k8192(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2, GM_ADDR gm3, GM_ADDR gm4) {
    Kernel_proj_w8a8_engine_1x4096_k8192 op;
    op.Init(gm0, gm1, gm2, gm3, gm4);
    op.Process();
}


extern "C" void proj_w8a8_engine_1x4096_k8192_do(uint32_t blockDim, void *stream, uint8_t *gm0, uint8_t *gm1, uint8_t *gm2, uint8_t *gm3, uint8_t *gm4) {
    proj_w8a8_engine_1x4096_k8192<<<blockDim, nullptr, stream>>>(gm0, gm1, gm2, gm3, gm4);
}
