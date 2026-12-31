// Round 467: an ORACLE for the GLM5-Next MLA block, in UPSTREAM'S OWN ABSORBED FORM.
//
// Round 463 established that the local llama.cpp build cannot load this checkpoint, so the MLA
// half cannot be checked by a token comparison either. This composes upstream's attention from
// ggml's PUBLIC ops, in the form build_attn_mha actually uses (src/llama-graph.cpp, non-flash
// branch), and the Rust side computes the SAME thing in the key-side form:
//
//   upstream (absorbed):  q_abs = wk_b^T q ; kq = latent . q_abs ; p = softmax(kq * s)
//                         kqv = latent^T . p ; out = wv_b . kqv
//   ours (key-side):      k_s = wk_b . latent_s ; v_s = wv_b . latent_s
//                         out = sum_s softmax(q . k_s * s) v_s
//
// The two are equal by associativity and linearity -- a claim this campaign has ASSERTED since
// round 461 and never measured. That equivalence is what this oracle tests, together with the
// scale: kq_scale = 1/sqrt(n_embd_head_k_mla) is applied to q^T W latent in BOTH forms, so the
// absorbed query's larger width (kv_lora_rank) is a red herring.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double frand(unsigned &s) { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffff) / 32768.0 - 1.0; }

int main(int argc, char **argv) {
    const int HD  = argc > 1 ? atoi(argv[1]) : 4;    // qk_nope_head_dim == n_embd_head_k_mla (n_rot == 0)
    const int LAT = argc > 2 ? atoi(argv[2]) : 6;    // kv_lora_rank
    const int H   = argc > 3 ? atoi(argv[3]) : 2;    // n_head
    const int N   = argc > 4 ? atoi(argv[4]) : 4;    // n_tokens
    unsigned seed = argc > 5 ? (unsigned)atoi(argv[5]) : 13u;
    const float scale = 1.0f / sqrtf((float) HD);    // upstream's kq_scale

    // q is UNABSORBED, [HD, H, N]; latent is [LAT, N]; wk_b is [HD, LAT, H]; wv_b is [LAT, HD, H].
    // Those two layouts are upstream's own declarations and are TRANSPOSED against each other.
    std::vector<double> q(HD*H*N), lat(LAT*N), wkb(HD*LAT*H), wvb(LAT*HD*H);
    for (auto &x : q)   x = 0.4*frand(seed);
    for (auto &x : lat) x = 0.5*frand(seed);
    for (auto &x : wkb) x = 0.3*frand(seed);
    for (auto &x : wvb) x = 0.3*frand(seed);

    ggml_init_params ip = { (size_t)512*1024*1024, nullptr, false };
    ggml_context *ctx = ggml_init(ip);

    ggml_tensor *tlat  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, LAT, N);     // the latent cache
    ggml_tensor *tlatT = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, LAT);     // its transpose, for kqv
    ggml_tensor *tmask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, N);       // causal, 0 / -inf
    std::vector<ggml_tensor *> touts(H), tq(H), tkb(H), tvb(H);
    for (int h = 0; h < H; ++h) {
        tq[h]  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HD, N);
        tkb[h] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, HD, LAT);   // ne[0] = HD is CONTRACTED
        tvb[h] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, LAT, HD);   // ne[0] = LAT is CONTRACTED
        // q_abs = wk_b^T q : mul_mat contracts ne[0], so [HD,LAT] x [HD,N] -> [LAT,N]
        ggml_tensor *qabs = ggml_mul_mat(ctx, tkb[h], tq[h]);
        // kq = latent . q_abs : [LAT,N_k] x [LAT,N_q] -> [N_k, N_q]
        ggml_tensor *kq = ggml_mul_mat(ctx, tlat, qabs);
        // the scale and the mask are applied INSIDE soft_max_ext, as upstream does
        ggml_tensor *p = ggml_soft_max_ext(ctx, kq, tmask, scale, 0.0f);
        // kqv = latent^T . p : [N_k,LAT] x [N_k,N_q] -> [LAT, N_q]
        ggml_tensor *kqv = ggml_mul_mat(ctx, tlatT, p);
        // out = wv_b . kqv : [LAT,HD] x [LAT,N_q] -> [HD, N_q]   -- v_mla AFTER the attention
        touts[h] = ggml_mul_mat(ctx, tvb[h], kqv);
    }

    ggml_cgraph *gf = ggml_new_graph(ctx);
    for (int h = 0; h < H; ++h) ggml_build_forward_expand(gf, touts[h]);

    {
        std::vector<float> fl(LAT*N), flT(N*LAT), fm(N*N);
        for (int t = 0; t < N; ++t)
            for (int c = 0; c < LAT; ++c) { fl[t*LAT+c] = (float)lat[t*LAT+c]; flT[c*N+t] = (float)lat[t*LAT+c]; }
        for (int qi = 0; qi < N; ++qi)
            for (int ki = 0; ki < N; ++ki) fm[qi*N+ki] = (ki <= qi) ? 0.0f : -INFINITY;   // causal
        memcpy(tlat->data,  fl.data(),  fl.size()*4);
        memcpy(tlatT->data, flT.data(), flT.size()*4);
        memcpy(tmask->data, fm.data(),  fm.size()*4);
        for (int h = 0; h < H; ++h) {
            std::vector<float> fq(HD*N), fk(HD*LAT), fv(LAT*HD);
            for (int t = 0; t < N; ++t) for (int r = 0; r < HD; ++r) fq[t*HD+r] = (float)q[(t*H+h)*HD+r];
            // wk_b's head slab in file order: element (i over HD, j over LAT) at j*HD + i
            for (int j = 0; j < LAT; ++j) for (int i = 0; i < HD; ++i) fk[j*HD+i] = (float)wkb[h*HD*LAT + j*HD + i];
            // wv_b's head slab: element (c over LAT, r over HD) at r*LAT + c
            for (int r = 0; r < HD; ++r) for (int c = 0; c < LAT; ++c) fv[r*LAT+c] = (float)wvb[h*LAT*HD + r*LAT + c];
            memcpy(tq[h]->data,  fq.data(), fq.size()*4);
            memcpy(tkb[h]->data, fk.data(), fk.size()*4);
            memcpy(tvb[h]->data, fv.data(), fv.size()*4);
        }
    }

    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ABORT: the CPU backend refused the composed MLA graph\n");
        return 2;
    }

    printf("MLA %d %d %d %d\n", HD, LAT, H, N);
    for (int j = 0; j < LAT; ++j) { printf("wkb"); for (int i = 0; i < HD*H; ++i) { int h = i / HD, ii = i % HD; printf(" %.17g", wkb[h*HD*LAT + j*HD + ii]); } printf("\n"); }
    for (int r = 0; r < HD; ++r) { printf("wvb"); for (int i = 0; i < LAT*H; ++i) { int h = i / LAT, cc = i % LAT; printf(" %.17g", wvb[h*LAT*HD + r*LAT + cc]); } printf("\n"); }
    for (int t = 0; t < N; ++t) {
        printf("q");   for (int i = 0; i < HD*H; ++i) printf(" %.17g", q[t*H*HD + i]); printf("\n");
        printf("lat"); for (int c = 0; c < LAT; ++c) printf(" %.17g", lat[t*LAT+c]); printf("\n");
        printf("o");
        for (int h = 0; h < H; ++h) { const float *o = (const float *)touts[h]->data; for (int r = 0; r < HD; ++r) printf(" %.17g", (double)o[t*HD+r]); }
        printf("\n");
    }
    return 0;
}
