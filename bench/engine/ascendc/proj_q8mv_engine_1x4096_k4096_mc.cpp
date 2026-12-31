#include "kernel_operator.h"

#ifndef TILE_OUT_FILL
#define TILE_OUT_FILL 0
#endif

// Multi-core Q8 matvec: out[1×4096] = w_q8[4096×4096] · x[4096] · scale[4096×4096]
// Each AI core handles a contiguous range of output rows via GetBlockIdx/GetBlockNum.
// Output buf7 is sized for the per-core slice only, then written to the correct GM offset.
class Kernel_proj_q8mv_engine_1x4096_k4096_mc {
public:
    __aicore__ inline Kernel_proj_q8mv_engine_1x4096_k4096_mc() {}
    __aicore__ inline void Init(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2, GM_ADDR gm3) {
        gm0Tensor.SetGlobalBuffer((__gm__ int8_t*)gm0, 16777216);
        gm1Tensor.SetGlobalBuffer((__gm__ float*)gm1, 16777216);
        gm2Tensor.SetGlobalBuffer((__gm__ float*)gm2, 16777216);
        gm3Tensor.SetGlobalBuffer((__gm__ float*)gm3, 16777216);
        // buf0: int8 codes for one row (k=4096 bytes)
        pipe.InitBuffer(tbuf0, 4096);
        // buf1: float x vector (k=4096 floats = 16384 bytes), shared across rows
        pipe.InitBuffer(tbuf1, 16384);
        // buf2: float scales for one row (k=4096 floats = 16384 bytes)
        pipe.InitBuffer(tbuf2, 16384);
        // buf3: float scratch for elementwise ops (k=4096 floats)
        pipe.InitBuffer(tbuf3, 16384);
        // buf4: ReduceSum workspace
        pipe.InitBuffer(tbuf4, 16384);
        // buf5: scalar result of ReduceSum
        pipe.InitBuffer(tbuf5, 32);
        // buf6: half-precision cast intermediate (k=4096 halfs = 8192 bytes)
        pipe.InitBuffer(tbuf6, 8192);
        // buf7: per-core output slice. Max rows per core = ceil(4096/1) = 4096.
        // With 20 cores: ceil(4096/20) = 205. With 48: ceil(4096/48) = 86.
        // Allocate for the worst single-core case (backward compat). 4096 floats = 16384 bytes.
        pipe.InitBuffer(tbuf7, 16384);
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

        const int32_t N_OUT = 4096;
        const int32_t K = 4096;

        // Multi-core row partitioning.
        int32_t core_id = AscendC::GetBlockIdx();
        int32_t num_cores = AscendC::GetBlockNum();
        int32_t rows_per_core = (N_OUT + num_cores - 1) / num_cores;
        int32_t start_row = core_id * rows_per_core;
        int32_t end_row = start_row + rows_per_core;
        if (end_row > N_OUT) end_row = N_OUT;
        int32_t my_rows = end_row - start_row;
        if (my_rows <= 0) return;

        // Load x vector (shared by all rows, each core loads its own copy into UB).
        AscendC::DataCopy(buf1, gm2Tensor, K);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t local_i = 0; local_i < my_rows; ++local_i) {
            int32_t global_i = start_row + local_i;
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::DataCopy(buf0, gm0Tensor[global_i * K], K);
            AscendC::DataCopy(buf2, gm1Tensor[global_i * K], K);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
            AscendC::Cast(buf6, buf0, AscendC::RoundMode::CAST_NONE, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Cast(buf3, buf6, AscendC::RoundMode::CAST_NONE, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(buf3, buf3, buf1, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Mul(buf3, buf3, buf2, K);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::ReduceSum(buf5, buf3, buf4, K);
            AscendC::PipeBarrier<PIPE_ALL>();
            buf7.SetValue(local_i, buf5.GetValue(0));
        }

        // Write this core's output slice to GM at the correct offset.
        AscendC::PipeBarrier<PIPE_ALL>();
        const uint32_t out_bytes = (uint32_t)(my_rows * sizeof(float));
        if (out_bytes % 32 == 0) {
            AscendC::DataCopy(gm3Tensor[start_row], buf7, my_rows);
        } else {
            AscendC::DataCopyExtParams sp{1, out_bytes, 0, 0, 0};
            AscendC::DataCopyPad(gm3Tensor[start_row], buf7, sp);
        }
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
    AscendC::GlobalTensor<float> gm1Tensor;
    AscendC::GlobalTensor<float> gm2Tensor;
    AscendC::GlobalTensor<float> gm3Tensor;
};

extern "C" __global__ __aicore__ void proj_q8mv_engine_1x4096_k4096_mc(GM_ADDR gm0, GM_ADDR gm1, GM_ADDR gm2, GM_ADDR gm3) {
    Kernel_proj_q8mv_engine_1x4096_k4096_mc op;
    op.Init(gm0, gm1, gm2, gm3);
    op.Process();
}

extern "C" void proj_q8mv_engine_1x4096_k4096_mc_do(uint32_t blockDim, void *stream, uint8_t *gm0, uint8_t *gm1, uint8_t *gm2, uint8_t *gm3) {
    proj_q8mv_engine_1x4096_k4096_mc<<<blockDim, nullptr, stream>>>(gm0, gm1, gm2, gm3);
}
