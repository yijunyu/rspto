// Round 476: a SECOND MLA oracle, whose inputs are the HIDDEN STATE and the WEIGHTS.
//
// Round 467's mla_oracle takes q and latent as GIVEN INPUTS, so it begins downstream of every
// RMS norm and every projection in the block. Round 475 found what that blind spot costs: the
// library reference path never applied attn_kv_a_norm at all -- it read the tensor for its
// LENGTH and discarded its values -- and on GLM-5.3-Flash-Q2 the first MLA block's output was
// wrong by 10.6x and the model emitted a different token. No oracle could see it.
//
// This one composes the WHOLE block from ggml's public ops, in upstream's order
// (src/models/deepseek2.cpp and glm5-next.cpp):
//
//   xin    = build_norm(x, attn_norm, RMS)                       -- rms_norm then mul
//   qa     = wq_a . xin ; qr = build_norm(qa, attn_q_a_norm, RMS) ; q = wq_b . qr
//   kva    = wkv_a_mqa . xin ; latent = build_norm(kva, attn_kv_a_norm, RMS)   <- round 475
//   per head, upstream's ABSORBED attention (as in mla_oracle):
//       q_abs = wk_b^T q ; kq = latent . q_abs ; p = softmax(kq * s)
//       kqv = latent^T . p ; o_h = wv_b . kqv
//   y      = wo . concat_h(o_h)
//
// Everything between x and y is therefore inside the compared region. The Rust side computes the
// same thing with mla_block::mla_n.
//
// THE GENERATOR SCALES x AWAY FROM UNIT RMS ON PURPOSE. With RMS(x) ~ 1 the leading attn_norm is
// nearly indistinguishable from its own absence, which would make this oracle weakest at exactly
// the kind of defect it exists to catch. x is drawn at scale 3.7 so the norm has work to do.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double frand(unsigned &s) { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffff) / 32768.0 - 1.0; }

int main(int argc, char **argv) {
    const int D   = argc > 1 ? atoi(argv[1]) : 8;    // n_embd
    const int QL  = argc > 2 ? atoi(argv[2]) : 5;    // q_lora_rank
    const int LAT = argc > 3 ? atoi(argv[3]) : 6;    // kv_lora_rank
    const int H   = argc > 4 ? atoi(argv[4]) : 2;    // n_head
    const int HD  = argc > 5 ? atoi(argv[5]) : 4;    // qk_nope_head_dim == n_embd_head_v
    const int N   = argc > 6 ? atoi(argv[6]) : 4;    // n_tokens
    unsigned seed = argc > 7 ? (unsigned)atoi(argv[7]) : 13u;
    const float eps   = 1e-6f;
    const float scale = 1.0f / sqrtf((float) HD);    // upstream's kq_scale

    // Flat buffers in the RUST reference's own order. For every matrix but wk_b / wv_b that order
    // IS ggml's: mv(m, x, k, rows) reads m[r*k + c], and ggml reads data[i1*ne0 + i0] with
    // ne0 = k, so the same buffer serves both sides with no shuffling.
    std::vector<double> x(D*N), an(D), qa_w(QL*D), qan(QL), qb_w(H*HD*QL),
                        kva_w(LAT*D), kvan(LAT), wkb(HD*LAT*H), wvb(LAT*HD*H), wo(D*H*HD);
    for (auto &v : x)     v = 3.7*frand(seed);          // deliberately NOT unit RMS
    for (auto &v : an)    v = 1.0 + 0.3*frand(seed);
    for (auto &v : qa_w)  v = 0.3*frand(seed);
    for (auto &v : qan)   v = 1.0 + 0.4*frand(seed);
    for (auto &v : qb_w)  v = 0.3*frand(seed);
    for (auto &v : kva_w) v = 0.3*frand(seed);
    for (auto &v : kvan)  v = 1.0 + 0.5*frand(seed);    // far from ones: round 475's defect
    for (auto &v : wkb)   v = 0.3*frand(seed);
    for (auto &v : wvb)   v = 0.3*frand(seed);
    for (auto &v : wo)    v = 0.2*frand(seed);

    ggml_init_params ip = { (size_t)1024*1024*1024, nullptr, false };
    ggml_context *ctx = ggml_init(ip);

    ggml_tensor *tx   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, N);
    ggml_tensor *tan  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D);
    ggml_tensor *tqa  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, QL);
    ggml_tensor *tqan = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, QL);
    ggml_tensor *tqb  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, QL, H*HD);
    ggml_tensor *tkva = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, LAT);
    ggml_tensor *tkvan= ggml_new_tensor_1d(ctx, GGML_TYPE_F32, LAT);
    ggml_tensor *two  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H*HD, D);
    ggml_tensor *tmask= ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);
    std::vector<ggml_tensor *> tkb(H), tvb(H);
    for (int h = 0; h < H; ++h) {
        tkb[h] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HD, LAT);   // ne[0] = HD is CONTRACTED
        tvb[h] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, LAT, HD);   // ne[0] = LAT is CONTRACTED
    }

    // build_norm(x, w, RMS) == mul(rms_norm(x, eps), w); ggml broadcasts the 1-d weight over N.
    ggml_tensor *xin = ggml_mul(ctx, ggml_rms_norm(ctx, tx, eps), tan);
    ggml_tensor *qr  = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_mul_mat(ctx, tqa, xin), eps), tqan);
    ggml_tensor *q   = ggml_mul_mat(ctx, tqb, qr);                         // [H*HD, N]
    ggml_tensor *lat = ggml_mul(ctx, ggml_rms_norm(ctx, ggml_mul_mat(ctx, tkva, xin), eps), tkvan);
    ggml_tensor *latT = ggml_cont(ctx, ggml_transpose(ctx, lat));          // [N, LAT], for kqv

    // The flat query splits into heads as [h*HD, (h+1)*HD). Expressed over ggml that is a strided
    // view of a [HD, H, N] reshape; ggml_cont materialises it so mul_mat sees a plain matrix.
    ggml_tensor *q3 = ggml_reshape_3d(ctx, q, HD, H, N);
    ggml_tensor *o = nullptr;
    for (int h = 0; h < H; ++h) {
        ggml_tensor *qh   = ggml_cont(ctx, ggml_view_2d(ctx, q3, HD, N, q3->nb[2], (size_t)h*q3->nb[1]));
        ggml_tensor *qabs = ggml_mul_mat(ctx, tkb[h], qh);                 // [LAT, N]
        ggml_tensor *kq   = ggml_mul_mat(ctx, lat, qabs);                  // [N_k, N_q]
        ggml_tensor *p    = ggml_soft_max_ext(ctx, kq, tmask, scale, 0.0f);
        ggml_tensor *kqv  = ggml_mul_mat(ctx, latT, p);                    // [LAT, N_q]
        ggml_tensor *oh   = ggml_mul_mat(ctx, tvb[h], kqv);                // [HD, N]
        o = (h == 0) ? oh : ggml_concat(ctx, o, oh, 0);                    // -> [H*HD, N]
    }
    ggml_tensor *y = ggml_mul_mat(ctx, two, o);                            // [D, N]

    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);

    {
        auto fill = [](ggml_tensor *t, const std::vector<double> &src) {
            std::vector<float> f(src.size());
            for (size_t i = 0; i < src.size(); ++i) f[i] = (float)src[i];
            memcpy(t->data, f.data(), f.size()*4);
        };
        fill(tx, x); fill(tan, an); fill(tqa, qa_w); fill(tqan, qan);
        fill(tqb, qb_w); fill(tkva, kva_w); fill(tkvan, kvan); fill(two, wo);
        std::vector<float> fm(N*N);
        for (int qi = 0; qi < N; ++qi)
            for (int ki = 0; ki < N; ++ki) fm[qi*N+ki] = (ki <= qi) ? 0.0f : -INFINITY;   // causal
        memcpy(tmask->data, fm.data(), fm.size()*4);
        for (int h = 0; h < H; ++h) {
            std::vector<float> fk(HD*LAT), fv(LAT*HD);
            // wk_b's head slab in file order: element (i over HD, j over LAT) at j*HD + i
            for (int j = 0; j < LAT; ++j) for (int i = 0; i < HD; ++i) fk[j*HD+i] = (float)wkb[h*HD*LAT + j*HD + i];
            // wv_b's head slab: element (c over LAT, r over HD) at r*LAT + c
            for (int r = 0; r < HD; ++r) for (int c = 0; c < LAT; ++c) fv[r*LAT+c] = (float)wvb[h*LAT*HD + r*LAT + c];
            memcpy(tkb[h]->data, fk.data(), fk.size()*4);
            memcpy(tvb[h]->data, fv.data(), fv.size()*4);
        }
    }

    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ABORT: the CPU backend refused the composed full-chain MLA graph\n");
        return 2;
    }

    auto row = [](const char *name, const std::vector<double> &v) {
        printf("%s", name);
        for (double d : v) printf(" %.17g", d);
        printf("\n");
    };
    printf("MLA2 %d %d %d %d %d %d %.17g\n", D, QL, LAT, H, HD, N, (double)eps);
    row("an", an); row("qa", qa_w); row("qan", qan); row("qb", qb_w);
    row("kva", kva_w); row("kvan", kvan); row("wo", wo);
    // wk_b and wv_b keep mla_oracle's own emission shape, so one reader serves both oracles.
    for (int j = 0; j < LAT; ++j) { printf("wkb"); for (int i = 0; i < HD*H; ++i) { int h = i / HD, ii = i % HD; printf(" %.17g", wkb[h*HD*LAT + j*HD + ii]); } printf("\n"); }
    for (int r = 0; r < HD; ++r) { printf("wvb"); for (int i = 0; i < LAT*H; ++i) { int h = i / LAT, cc = i % LAT; printf(" %.17g", wvb[h*LAT*HD + r*LAT + cc]); } printf("\n"); }
    for (int t = 0; t < N; ++t) {
        printf("x"); for (int c = 0; c < D; ++c) printf(" %.17g", x[t*D+c]); printf("\n");
        printf("y");
        const float *yy = (const float *)y->data;
        for (int c = 0; c < D; ++c) printf(" %.17g", (double)yy[t*D+c]);
        printf("\n");
    }
    return 0;
}
