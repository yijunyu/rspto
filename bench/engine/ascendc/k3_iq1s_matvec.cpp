/*
 * Kimi-K3's routed-expert projections on the NPU, reading GGUF IQ1_S blocks INLINE.
 *
 * Why this kernel exists: K3's experts are IQ1_S (50 B per 256 weights, 1.5625 bits). The only
 * expert kernels on this host are (a) Q2_K 84-byte-block kernels for GLM's (4096,2048) and (b)
 * w8a8 kernels for (4096,2048)/(5120,2304) -- none of which matches K3's LATENT-MoE shapes (latent 3584 -> 3072 gate/up,
 * 3072 -> 3584 down), and the f32 expert kernels in the model corpus would need ~390 GB of f32
 * uploads per token. This kernel dequantises IQ1_S on the fly on the device, so one token
 * uploads only the ~9.4 GiB of packed blocks its 16 selected experts hold.
 *
 * Format (the same one `engine_core::glm5_stream::dequant_iq1_s` and `dot_iq1s_f64` implement):
 *   block 50 B = d(f16, 0..2) | qs[32](2..34) | qh[16]u16(34..50)
 *   per ib in 0..8: dl = d * (2*((qh>>12)&7)+1); delta = +-0.125 from qh bit 15;
 *   per l in 0..4: gi = qs[4*ib+l] | (((qh >> 3l) & 7) << 8); eight weights from
 *   iq1s_grid[gi] (2048 x u64 -> 8 x i8), y = dl * (grid[j] + delta) * x[...].
 *
 * FIRST CUT, correctness over speed: scalar GM loads, one row per loop iteration, rows split
 * across the block dimension. The grid table arrives as a GM int8[16384] argument rather than a
 * .rodata constant -- `ld -r -Ttext=0` places a .rodata at VMA 0 and overlaps .text (round 355).
 */

#include "kernel_operator.h"

using namespace AscendC;

namespace {

constexpr int32_t QK = 256; // elements per block
constexpr int32_t BLK = 50; // bytes per block
// Row sub-blocks per expert for the BATCHED entry points. 3 x 16 selected experts = 48,
// which is exactly Ascend910B2's vector_core_cnt; raising it past that oversubscribes.
constexpr int32_t K3_IQ1S_SPLIT = 3;

__aicore__ inline float iq1s_half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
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

template <int32_t K, int32_t N>
class Kernel_k3_iq1s_matvec {
public:
    __aicore__ inline Kernel_k3_iq1s_matvec() {}

    __aicore__ inline void Init(GM_ADDR gm_w, GM_ADDR gm_x, GM_ADDR gm_grid, GM_ADDR gm_y) {
        w_ = (__gm__ uint8_t*)gm_w;
        x_ = (__gm__ float*)gm_x;
        grid_ = (__gm__ int8_t*)gm_grid;
        y_ = (__gm__ float*)gm_y;
    }

    __aicore__ inline void Process() {
        constexpr int32_t nb = K / QK;
        constexpr uint32_t row_bytes = (uint32_t)(nb * BLK);
        const uint32_t cores = AscendC::GetBlockNum();
        const uint32_t core = AscendC::GetBlockIdx();
        const int32_t per = (int32_t)((N + (int32_t)cores - 1) / (int32_t)cores);
        const int32_t r0 = (int32_t)core * per;
        const int32_t r1 = r0 + per > N ? N : r0 + per;
        for (int32_t r = r0; r < r1; ++r) {
            const __gm__ uint8_t* row = w_ + (uint64_t)r * row_bytes;
            float acc = 0.0f;
            for (int32_t b = 0; b < nb; ++b) {
                const __gm__ uint8_t* blk = row + b * BLK;
                const float d = iq1s_half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
                const int32_t base = b * QK;
                for (int32_t ib = 0; ib < 8; ++ib) {
                    const uint16_t qh = (uint16_t)(blk[34 + 2 * ib] | (blk[35 + 2 * ib] << 8));
                    const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
                    const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                    for (int32_t l = 0; l < 4; ++l) {
                        const int32_t gi = (int32_t)blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
                        const __gm__ int8_t* g = grid_ + gi * 8;
                        const int32_t xb = base + ib * 32 + l * 8;
                        for (int32_t j = 0; j < 8; ++j) {
                            const float wv = dl * ((float)g[j] + delta);
                            acc += wv * x_[xb + j];
                        }
                    }
                }
            }
            y_[r] = acc;
        }
    }

private:
    __gm__ uint8_t* w_;
    __gm__ float* x_;
    __gm__ int8_t* grid_;
    __gm__ float* y_;
};


// Expert-BATCHED IQ1_S projections: one launch per projection for ALL selected experts of a
// layer, with the expert planes addressed through a GM array of device pointers. The per-expert
// entries above cost one launch and one stream sync each -- 16 experts x 3 projections x 92
// layers = 4416 launches per token, which is why the first end-to-end run took 11.6 h for 128
// tokens. These carry the whole projection in one launch, the same lesson round 355 recorded for
// Q2_K.
//
//   k3_iq1s_gu_3072_3584 : y[e*2*inter + r] = gate, y[e*2*inter + inter + r] = up
//   k3_iq1s_dn_3584_3072 : y[e*latent + r]    = down
// SPLIT partitions each expert's output rows across SPLIT blocks, so a layer launches
// blockDim = n_exp * SPLIT. Round 694 measured both launches at one block per expert --
// 16 blocks on a part with 48 vector cores (Ascend910B2: vector_core_cnt 48), leaving 32
// AIVs idle for the whole launch, which is 41% of the token in gate/up alone.
template <int32_t K, int32_t N, bool DUAL, int32_t SPLIT = 1>
class Kernel_k3_iq1s_batch {
public:
    __aicore__ inline Kernel_k3_iq1s_batch() {}

    __aicore__ inline void Init(GM_ADDR gm_p0, GM_ADDR gm_p1, GM_ADDR gm_x, GM_ADDR gm_grid, GM_ADDR gm_y) {
        p0_ = (__gm__ uint64_t*)gm_p0;
        p1_ = (__gm__ uint64_t*)gm_p1;
        x_ = (__gm__ float*)gm_x;
        grid_ = (__gm__ int8_t*)gm_grid;
        y_ = (__gm__ float*)gm_y;
    }

    __aicore__ inline float row_dot(const __gm__ uint8_t* row, const __gm__ float* xv) const {
        constexpr int32_t nb = K / QK;
        float acc = 0.0f;
        for (int32_t b = 0; b < nb; ++b) {
            const __gm__ uint8_t* blk = row + b * BLK;
            const float d = iq1s_half_to_float((uint16_t)(blk[0] | (blk[1] << 8)));
            const int32_t base = b * QK;
            for (int32_t ib = 0; ib < 8; ++ib) {
                const uint16_t qh = (uint16_t)(blk[34 + 2 * ib] | (blk[35 + 2 * ib] << 8));
                const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
                const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
                for (int32_t l = 0; l < 4; ++l) {
                    const int32_t gi = (int32_t)blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8);
                    const __gm__ int8_t* g = grid_ + gi * 8;
                    const int32_t xb = base + ib * 32 + l * 8;
                    for (int32_t j = 0; j < 8; ++j) {
                        acc += dl * ((float)g[j] + delta) * xv[xb + j];
                    }
                }
            }
        }
        return acc;
    }

    __aicore__ inline void Process() {
        constexpr uint32_t row_bytes = (uint32_t)((K / QK) * BLK);
        // SPLIT blocks per selected expert: the host launches with blockDim = n_exp * SPLIT, so
        // the block index carries BOTH the expert and which row chunk of it this block owns, and
        // no count word has to travel in the pointer list. SPLIT == 1 is the original mapping.
        const uint32_t bid = AscendC::GetBlockIdx();
        const uint32_t e = bid / (uint32_t)SPLIT;
        const int32_t sub = (int32_t)(bid % (uint32_t)SPLIT);
        // Contiguous chunk, not a stride-SPLIT walk: a block's row reads then stay sequential in
        // GM. ceil-divide so N need not be a multiple of SPLIT (down is 3584 rows over 3 blocks =
        // 1195/1195/1194); the clamp is what keeps the last chunk in bounds.
        constexpr int32_t rows_per = (N + SPLIT - 1) / SPLIT;
        const int32_t r_begin = sub * rows_per;
        const int32_t r_end = (r_begin + rows_per < N) ? (r_begin + rows_per) : N;
        const __gm__ uint8_t* g0 = (const __gm__ uint8_t*)(uintptr_t)p0_[e];
        const __gm__ uint8_t* g1 = (const __gm__ uint8_t*)(uintptr_t)p1_[e];
        // The gate/up launch shares ONE activation across experts; the down launch reads this
        // expert's own act slice at x_ + e*K.
        const __gm__ float* xv = DUAL ? x_ : (x_ + (int64_t)e * K);
        // Every y_ element below is written by exactly one block: the chunks partition [0, N) and
        // the expert index is disjoint across blocks, so no barrier or flag is needed.
        if (DUAL) {
            for (int32_t r = r_begin; r < r_end; ++r) {
                y_[(int64_t)e * 2 * N + r] = row_dot(g0 + (uint64_t)r * row_bytes, xv);
                y_[(int64_t)e * 2 * N + N + r] = row_dot(g1 + (uint64_t)r * row_bytes, xv);
            }
        } else {
            for (int32_t r = r_begin; r < r_end; ++r) {
                y_[(int64_t)e * N + r] = row_dot(g0 + (uint64_t)r * row_bytes, xv);
            }
        }
    }

private:
    __gm__ uint64_t* p0_;
    __gm__ uint64_t* p1_;
    __gm__ float* x_;
    __gm__ int8_t* grid_;
    __gm__ float* y_;
};

} // namespace

// gate/up: 3072 rows, contraction 3584 (K3 expert_latent_length = 3584,
// expert_feed_forward_length = 3072).
extern "C" __global__ __aicore__ void k3_iq1s_3072_3584(GM_ADDR gm_w, GM_ADDR gm_x, GM_ADDR gm_grid, GM_ADDR gm_y) {
    Kernel_k3_iq1s_matvec<3584, 3072> op;
    op.Init(gm_w, gm_x, gm_grid, gm_y);
    op.Process();
}

extern "C" void k3_iq1s_3072_3584_do(uint32_t blockDim, void* stream, uint8_t* gm_w, uint8_t* gm_x, uint8_t* gm_grid, uint8_t* gm_y) {
    k3_iq1s_3072_3584<<<blockDim, nullptr, stream>>>(gm_w, gm_x, gm_grid, gm_y);
}

// down: 3584 rows, contraction 3072.
extern "C" __global__ __aicore__ void k3_iq1s_3584_3072(GM_ADDR gm_w, GM_ADDR gm_x, GM_ADDR gm_grid, GM_ADDR gm_y) {
    Kernel_k3_iq1s_matvec<3072, 3584> op;
    op.Init(gm_w, gm_x, gm_grid, gm_y);
    op.Process();
}

extern "C" void k3_iq1s_3584_3072_do(uint32_t blockDim, void* stream, uint8_t* gm_w, uint8_t* gm_x, uint8_t* gm_grid, uint8_t* gm_y) {
    k3_iq1s_3584_3072<<<blockDim, nullptr, stream>>>(gm_w, gm_x, gm_grid, gm_y);
}

extern "C" __global__ __aicore__ void k3_iq1s_gu_3072_3584(GM_ADDR gm_pg, GM_ADDR gm_pu, GM_ADDR gm_x, GM_ADDR gm_grid, GM_ADDR gm_y) {
    Kernel_k3_iq1s_batch<3584, 3072, true, K3_IQ1S_SPLIT> op;
    op.Init(gm_pg, gm_pu, gm_x, gm_grid, gm_y);
    op.Process();
}

extern "C" void k3_iq1s_gu_3072_3584_do(uint32_t blockDim, void* stream, uint8_t* gm_pg, uint8_t* gm_pu, uint8_t* gm_x, uint8_t* gm_grid, uint8_t* gm_y) {
    k3_iq1s_gu_3072_3584<<<blockDim, nullptr, stream>>>(gm_pg, gm_pu, gm_x, gm_grid, gm_y);
}

extern "C" __global__ __aicore__ void k3_iq1s_dn_3584_3072(GM_ADDR gm_pd, GM_ADDR gm_unused, GM_ADDR gm_act, GM_ADDR gm_grid, GM_ADDR gm_y) {
    Kernel_k3_iq1s_batch<3072, 3584, false, K3_IQ1S_SPLIT> op;
    op.Init(gm_pd, gm_unused, gm_act, gm_grid, gm_y);
    op.Process();
}

extern "C" void k3_iq1s_dn_3584_3072_do(uint32_t blockDim, void* stream, uint8_t* gm_pd, uint8_t* gm_unused, uint8_t* gm_act, uint8_t* gm_grid, uint8_t* gm_y) {
    k3_iq1s_dn_3584_3072<<<blockDim, nullptr, stream>>>(gm_pd, gm_unused, gm_act, gm_grid, gm_y);
}
