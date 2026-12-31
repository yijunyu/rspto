#include "kernel_operator.h"

// NATIVE Q2_K matvec: y[1x4096] = W[4096x2048] · x[2048], where W is the GGUF Q2_K layout
// (84-byte blocks of 256 weights) read straight from the device -- no host dequantisation and no
// per-element f32 scale planes. Round 354: GLM-5.3-Flash keeps its experts in Q2_K, and expanding
// them to int8 (the only expert device path the engine had) costs 312 GiB across the model, i.e.
// six 61 GiB cards; the raw blocks keep it at 102.5 GiB, which fits in three.
//
// Per 256-weight block: 16 scale bytes, 64 packed qs bytes, f16 d, f16 dmin;
//   w = d*(sc&0xF) * q - dmin*(sc>>4),  q in 0..3
// decoded per sub-block into a 256-float UB row, then one vector Mul + ReduceSum against x.
//
// Shapes: k = 4096 (8 blocks per row), out = 4096 (down). The down projection is the twin
// kernel proj_q2k_engine_1x4096_k2048_mc.
class Kernel_proj_q2k_engine_1x4096_k2048_mc {
public:
    __aicore__ inline Kernel_proj_q2k_engine_1x4096_k2048_mc() {}

    __aicore__ inline void Init(GM_ADDR gm_w, GM_ADDR gm_x, GM_ADDR gm_y) {
        const int32_t N_OUT = 4096;
        const int32_t K = 2048;
        const int32_t ROW_BYTES = (K / 256) * 84;  // 1344
        wTensor.SetGlobalBuffer((__gm__ uint8_t*)gm_w, (uint64_t)N_OUT * ROW_BYTES);
        xTensor.SetGlobalBuffer((__gm__ float*)gm_x, (uint64_t)K);
        yTensor.SetGlobalBuffer((__gm__ float*)gm_y, (uint64_t)N_OUT);
        pipe.InitBuffer(tb_w, 672);       // one row of Q2_K blocks
        pipe.InitBuffer(tb_x, K * 4);     // f32 activation (8 KB)
        pipe.InitBuffer(tb_v, 256 * 4);   // one decoded 256-value block
        pipe.InitBuffer(tb_m, 256 * 4);   // product scratch
        pipe.InitBuffer(tb_s, 32);        // ReduceSum scalar
        pipe.InitBuffer(tb_r, 256 * 4);   // ReduceSum workspace
        pipe.InitBuffer(tb_y, N_OUT * 4); // this core's outputs
    }

    __aicore__ inline void Process() {
        const int32_t N_OUT = 4096;
        const int32_t K = 2048;
        const int32_t ROW_BYTES = (K / 256) * 84;

        AscendC::LocalTensor<uint8_t> wrow = tb_w.Get<uint8_t>();
        AscendC::LocalTensor<float> xv = tb_x.Get<float>();
        AscendC::LocalTensor<float> v = tb_v.Get<float>();
        AscendC::LocalTensor<float> m = tb_m.Get<float>();
        AscendC::LocalTensor<float> s = tb_s.Get<float>();
        AscendC::LocalTensor<float> red = tb_r.Get<float>();
        AscendC::LocalTensor<float> yv = tb_y.Get<float>();

        const int32_t core_id = AscendC::GetBlockIdx();
        const int32_t cores = AscendC::GetBlockNum();
        const int32_t per = (N_OUT + cores - 1) / cores;
        const int32_t start = core_id * per;
        int32_t end = start + per;
        if (end > N_OUT) end = N_OUT;
        const int32_t rows = end - start;
        if (rows <= 0) return;

        AscendC::DataCopy(xv, xTensor, K);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t r = 0; r < rows; ++r) {
            const int32_t row = start + r;
            AscendC::DataCopy(wrow, wTensor[row * ROW_BYTES], ROW_BYTES);
            AscendC::PipeBarrier<PIPE_ALL>();
            float acc = 0.0f;
            for (int32_t b = 0; b < K / 256; ++b) {
                const int32_t base = b * 84;
                // f16 d / dmin (little endian halves at offsets 80 and 82).
                const uint16_t dh = (uint16_t)wrow.GetValue(base + 80) |
                                    ((uint16_t)wrow.GetValue(base + 81) << 8);
                const uint16_t mh = (uint16_t)wrow.GetValue(base + 82) |
                                    ((uint16_t)wrow.GetValue(base + 83) << 8);
                const float d = half_to_float(dh);
                const float dm = half_to_float(mh);
                for (int32_t sb = 0; sb < 16; ++sb) {
                    const uint8_t sc = wrow.GetValue(base + sb);
                    const float dl = d * (float)(int32_t)(sc & 0x0F);
                    const float ml = dm * (float)(int32_t)(sc >> 4);
                    const int32_t q_off = ((sb / 8) * 32 + (sb & 1) * 16);
                    const uint8_t shift = (uint8_t)((((sb / 2) & 3)) * 2);
                    const uint8_t mask = (uint8_t)(0x03u << shift);
                    for (int32_t k = 0; k < 16; ++k) {
                        const uint8_t q = (uint8_t)((wrow.GetValue(base + 16 + q_off + k) & mask) >> shift);
                        v.SetValue(sb * 16 + k, dl * (float)(int32_t)q - ml);
                    }
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::Mul(m, v, xv[b * 256], 256);
                AscendC::PipeBarrier<PIPE_V>();
                AscendC::ReduceSum(s, m, red, 256);
                AscendC::PipeBarrier<PIPE_ALL>();
                acc += s.GetValue(0);
            }
            yv.SetValue(r, acc);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        const uint32_t out_bytes = (uint32_t)(rows * sizeof(float));
        if (out_bytes % 32 == 0) {
            AscendC::DataCopy(yTensor[start], yv, rows);
        } else {
            AscendC::DataCopyExtParams sp{1, out_bytes, 0, 0, 0};
            AscendC::DataCopyPad(yTensor[start], yv, sp);
        }
    }

private:
    // f16 -> f32 for small exponents, matching the host decoder's value exactly.
    __aicore__ inline float half_to_float(uint16_t h) {
        const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t man = h & 0x3FFu;
        uint32_t bits;
        if (exp == 0) {
            if (man == 0) {
                bits = sign;
            } else {
                // subnormal
                int shift = 0;
                while ((man & 0x400u) == 0) {
                    man <<= 1;
                    ++shift;
                }
                man &= 0x3FFu;
                const uint32_t e = 127 - 15 - shift + 1;
                bits = sign | (e << 23) | (man << 13);
            }
        } else if (exp == 0x1F) {
            bits = sign | 0x7F800000u | (man << 13);
        } else {
            bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
        }
        union {
            uint32_t u;
            float f;
        } cv;
        cv.u = bits;
        return cv.f;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb_w;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb_x;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb_v;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb_m;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb_s;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb_r;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tb_y;
    AscendC::GlobalTensor<uint8_t> wTensor;
    AscendC::GlobalTensor<float> xTensor;
    AscendC::GlobalTensor<float> yTensor;
};

extern "C" __global__ __aicore__ void proj_q2k_engine_1x4096_k2048_mc(GM_ADDR gm_w, GM_ADDR gm_x, GM_ADDR gm_y) {
    Kernel_proj_q2k_engine_1x4096_k2048_mc op;
    op.Init(gm_w, gm_x, gm_y);
    op.Process();
}

extern "C" void proj_q2k_engine_1x4096_k2048_mc_do(uint32_t blockDim, void *stream, uint8_t *gm_w, uint8_t *gm_x, uint8_t *gm_y) {
    proj_q2k_engine_1x4096_k2048_mc<<<blockDim, nullptr, stream>>>(gm_w, gm_x, gm_y);
}