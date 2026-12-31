// Round 465: a WHOLE-BLOCK oracle for kda_block::block, needing no model and no checkpoint.
//
// Round 463 established that the local llama.cpp build cannot load this checkpoint (it fails on a
// required hyperparameter, attention.indexer.kpool, before touching a tensor), so the end-to-end
// check cannot be a token comparison. This composes the ENTIRE KDA block out of ggml's PUBLIC ops,
// in the order read off upstream's build_kda_layer in round 464:
//
//   ssm_conv -> silu -> gdn_l2_norm(1e-6) on Q and K -> gated_delta_net_ext
//            -> reshape(head_dim, n_head, n_tokens) -> rms_norm * o_norm -> * sigmoid(g2)
//
// Two upstream helpers are not public ggml, so they are composed from ops, using the equivalences
// round 455 verified numerically:
//   build_gdn_l2_norm(x, eps) == scale(rms_norm(x, eps/n), 1/sqrt(n))   == x / sqrt(sum(x^2) + eps)
//   build_norm(x, w, RMS)     == mul(rms_norm(x, eps), w)
//
// The per-op oracles of rounds 454-456 could not see COMPOSITION errors by construction: four of
// the ten divergences closed so far were in the order or placement of pieces, not in a piece.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double frand(unsigned &s) { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffff) / 32768.0 - 1.0; }

int main(int argc, char **argv) {
    const int S = argc > 1 ? atoi(argv[1]) : 4;    // head_dim
    const int H = argc > 2 ? atoi(argv[2]) : 2;    // n_head_kda
    const int T = argc > 3 ? atoi(argv[3]) : 3;    // n_tokens
    unsigned seed = argc > 4 ? (unsigned)atoi(argv[4]) : 11u;
    const int DC = 4;                              // d_conv, GLM-5.3's conv_kernel
    const int DI = S * H;                          // d_inner
    const int NS = 1;
    const double BOUND = -5.0;                     // the checkpoint's gate_lower_bound
    const float  RMS_EPS = 1e-5f;                  // attention.layer_norm_rms_epsilon
    const float  L2_EPS  = 1e-6f;                  // build_kda_layer's own constexpr

    // --- inputs, in the SAME convention kda_block::block takes them ---
    std::vector<double> qd(T*DI), kd(T*DI), vd(T*DI), fd(T*DI), dtb(DI), alog(H), betad(T*H), onw(S), ogate(T*DI);
    std::vector<double> cq(DC*DI), ck(DC*DI), cv(DC*DI);   // NEWEST-FIRST per channel, our convention
    // ROUND 465: a NONZERO conv history, so round 453's carried KdaState is exercised. It was the
    // one closed KDA divergence no oracle had ever touched: with zero history both sides agree
    // trivially, since zero-padding and an empty carry are numerically identical. hq[ch][0] is the
    // value at time -1, [1] at -2, [2] at -3 -- our newest-first convention, the REVERSE of the
    // oldest-first order ggml_ssm_conv's sx window wants.
    std::vector<double> hq((DC-1)*DI), hk((DC-1)*DI), hv((DC-1)*DI);
    for (int i = 0; i < DI; ++i) {
        dtb[i] = -0.8 + 0.4*frand(seed);
        for (int j = 0; j < DC; ++j) {
            cq[i*DC+j] = 0.5*frand(seed);
            ck[i*DC+j] = 0.5*frand(seed);
            cv[i*DC+j] = 0.5*frand(seed);
        }
        for (int j = 0; j < DC-1; ++j) {
            hq[i*(DC-1)+j] = 0.3*frand(seed);
            hk[i*(DC-1)+j] = 0.3*frand(seed);
            hv[i*(DC-1)+j] = 0.4*frand(seed);
        }
    }
    for (int h = 0; h < H; ++h) alog[h] = 1.5 + 0.4*frand(seed);
    for (int i = 0; i < S;  ++i) onw[i]  = 0.7 + 0.2*frand(seed);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < DI; ++i) {
            qd[t*DI+i] = 0.3*frand(seed);
            kd[t*DI+i] = 0.3*frand(seed);
            vd[t*DI+i] = 0.4*frand(seed);
            fd[t*DI+i] = 0.5*frand(seed);
            ogate[t*DI+i] = 1.0/(1.0 + exp(-(0.6*frand(seed))));   // already sigmoid-ed
        }
        for (int h = 0; h < H; ++h) betad[t*H+h] = 1.0/(1.0 + exp(-(0.5*frand(seed))));
    }

    ggml_init_params ip = { (size_t)512*1024*1024, nullptr, false };
    ggml_context *ctx = ggml_init(ip);

    // --- conv: sx is [DC-1+T, DI, NS] time-contiguous, history zero; c is [DC, DI] ---
    // ggml_ssm_conv's c[0] multiplies the OLDEST element of the window, which is the REVERSE of
    // our newest-first taps -- round 456's finding. Reverse here, so the Rust side keeps its order.
    ggml_tensor *sxq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DC-1+T, DI, NS);
    ggml_tensor *sxk = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DC-1+T, DI, NS);
    ggml_tensor *sxv = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, DC-1+T, DI, NS);
    ggml_tensor *tcq = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, DC, DI);
    ggml_tensor *tck = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, DC, DI);
    ggml_tensor *tcv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, DC, DI);

    ggml_tensor *Q = ggml_silu(ctx, ggml_ssm_conv(ctx, sxq, tcq));   // [DI, T, NS]
    ggml_tensor *K = ggml_silu(ctx, ggml_ssm_conv(ctx, sxk, tck));
    ggml_tensor *V = ggml_silu(ctx, ggml_ssm_conv(ctx, sxv, tcv));

    // --- to [S, H, T, NS]; DI = S*H is contiguous so the reshape is a view ---
    Q = ggml_reshape_4d(ctx, ggml_cont(ctx, Q), S, H, T, NS);
    K = ggml_reshape_4d(ctx, ggml_cont(ctx, K), S, H, T, NS);
    V = ggml_reshape_4d(ctx, ggml_cont(ctx, V), S, H, T, NS);

    // --- the FLA l2 norm, over ne[0] = head_dim ---
    Q = ggml_scale(ctx, ggml_rms_norm(ctx, Q, L2_EPS/(float)S), 1.0f/sqrtf((float)S));
    K = ggml_scale(ctx, ggml_rms_norm(ctx, K, L2_EPS/(float)S), 1.0f/sqrtf((float)S));

    // --- the decay gate, exactly upstream's bound branch, with A = -exp(a_log) ---
    ggml_tensor *tg = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, NS);   // filled with f + dt_bias
    ggml_tensor *tA = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, H, 1);       // -exp(a_log)
    ggml_tensor *g1 = ggml_reshape_3d(ctx, tg, S, H, T);
    g1 = ggml_mul(ctx, g1, tA);
    g1 = ggml_sigmoid(ctx, ggml_scale(ctx, g1, -1.0f));
    g1 = ggml_scale(ctx, g1, (float)BOUND);
    g1 = ggml_reshape_4d(ctx, ggml_cont(ctx, g1), S, H, T, NS);

    ggml_tensor *tb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, NS);
    ggml_tensor *ts = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, NS);
    ggml_tensor *out = ggml_gated_delta_net_ext(ctx, Q, K, V, g1, tb, ts,
                                                nullptr, nullptr, nullptr, nullptr, false);
    // The op returns {S*H, n_tokens + state_rows, 1, 1}: the FINAL STATE is appended as extra
    // ROWS (ggml.c:45 of the impl), so the outputs are the first n_tokens rows, not the whole
    // tensor. Take that view before reshaping -- reshaping the whole thing fails the nelements
    // assert, which is how this was found.
    ggml_tensor *orows = ggml_cont(ctx, ggml_view_2d(ctx, out, S*H, T, out->nb[1], 0));

    // --- RMSNorm(o) * w, then * sigmoid(g2) ---
    ggml_tensor *o3 = ggml_reshape_3d(ctx, orows, S, H, T);
    ggml_tensor *tw = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S);
    ggml_tensor *normed = ggml_mul(ctx, ggml_rms_norm(ctx, o3, RMS_EPS), tw);
    ggml_tensor *tog = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, S, H, T);     // already sigmoid-ed
    ggml_tensor *gated = ggml_mul(ctx, normed, tog);

    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, gated);

    // --- fill ---
    {
        std::vector<float> bq((DC-1+T)*DI, 0.f), bk((DC-1+T)*DI, 0.f), bv((DC-1+T)*DI, 0.f);
        for (int i = 0; i < DI; ++i) {
            // the history occupies the first DC-1 slots, OLDEST first: slot DC-2 is time -1.
            for (int j = 0; j < DC-1; ++j) {
                bq[i*(DC-1+T) + (DC-2-j)] = (float)hq[i*(DC-1)+j];
                bk[i*(DC-1+T) + (DC-2-j)] = (float)hk[i*(DC-1)+j];
                bv[i*(DC-1+T) + (DC-2-j)] = (float)hv[i*(DC-1)+j];
            }
            for (int t = 0; t < T; ++t) {
                bq[i*(DC-1+T) + (DC-1) + t] = (float)qd[t*DI+i];
                bk[i*(DC-1+T) + (DC-1) + t] = (float)kd[t*DI+i];
                bv[i*(DC-1+T) + (DC-1) + t] = (float)vd[t*DI+i];
            }
        }
        memcpy(sxq->data, bq.data(), bq.size()*4);
        memcpy(sxk->data, bk.data(), bk.size()*4);
        memcpy(sxv->data, bv.data(), bv.size()*4);
        std::vector<float> fq(DC*DI), fk(DC*DI), fv(DC*DI);
        for (int i = 0; i < DI; ++i)
            for (int j = 0; j < DC; ++j) {       // reverse: ggml c[0] is the oldest tap
                fq[i*DC+j] = (float)cq[i*DC + (DC-1-j)];
                fk[i*DC+j] = (float)ck[i*DC + (DC-1-j)];
                fv[i*DC+j] = (float)cv[i*DC + (DC-1-j)];
            }
        memcpy(tcq->data, fq.data(), fq.size()*4);
        memcpy(tck->data, fk.data(), fk.size()*4);
        memcpy(tcv->data, fv.data(), fv.size()*4);
        std::vector<float> gg(DI*T), bb(H*T), ww(S), og(DI*T), aa(H);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < DI; ++i) { gg[t*DI+i] = (float)(fd[t*DI+i] + dtb[i]); og[t*DI+i] = (float)ogate[t*DI+i]; }
            for (int h = 0; h < H; ++h) bb[t*H+h] = (float)betad[t*H+h];
        }
        for (int h = 0; h < H; ++h) aa[h] = (float)(-exp(alog[h]));
        for (int i = 0; i < S; ++i) ww[i] = (float)onw[i];
        memcpy(tg->data, gg.data(), gg.size()*4);
        memcpy(tA->data, aa.data(), aa.size()*4);
        memcpy(tb->data, bb.data(), bb.size()*4);
        memcpy(tw->data, ww.data(), ww.size()*4);
        memcpy(tog->data, og.data(), og.size()*4);
        memset(ts->data, 0, ggml_nbytes(ts));
    }

    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ABORT: the CPU backend refused the composed graph\n");
        return 2;
    }

    const float *g = (const float *)gated->data;
    printf("BLOCK %d %d %d %.17g\n", S, H, T, BOUND);
    printf("alog");   for (int h=0;h<H;++h)  printf(" %.17g", alog[h]); printf("\n");
    printf("dtbias"); for (int i=0;i<DI;++i) printf(" %.17g", dtb[i]);  printf("\n");
    printf("onw");    for (int i=0;i<S;++i)  printf(" %.17g", onw[i]);  printf("\n");
    for (int i=0;i<DI;++i) { printf("convq"); for (int j=0;j<DC;++j) printf(" %.17g", cq[i*DC+j]); printf("\n"); }
    for (int i=0;i<DI;++i) { printf("convk"); for (int j=0;j<DC;++j) printf(" %.17g", ck[i*DC+j]); printf("\n"); }
    for (int i=0;i<DI;++i) { printf("convv"); for (int j=0;j<DC;++j) printf(" %.17g", cv[i*DC+j]); printf("\n"); }
    for (int i=0;i<DI;++i) { printf("histq"); for (int j=0;j<DC-1;++j) printf(" %.17g", hq[i*(DC-1)+j]); printf("\n"); }
    for (int i=0;i<DI;++i) { printf("histk"); for (int j=0;j<DC-1;++j) printf(" %.17g", hk[i*(DC-1)+j]); printf("\n"); }
    for (int i=0;i<DI;++i) { printf("histv"); for (int j=0;j<DC-1;++j) printf(" %.17g", hv[i*(DC-1)+j]); printf("\n"); }
    for (int t=0;t<T;++t) {
        printf("q");     for (int i=0;i<DI;++i) printf(" %.17g", qd[t*DI+i]); printf("\n");
        printf("k");     for (int i=0;i<DI;++i) printf(" %.17g", kd[t*DI+i]); printf("\n");
        printf("v");     for (int i=0;i<DI;++i) printf(" %.17g", vd[t*DI+i]); printf("\n");
        printf("f");     for (int i=0;i<DI;++i) printf(" %.17g", fd[t*DI+i]); printf("\n");
        printf("beta");  for (int h=0;h<H;++h)  printf(" %.17g", betad[t*H+h]); printf("\n");
        printf("ogate"); for (int i=0;i<DI;++i) printf(" %.17g", ogate[t*DI+i]); printf("\n");
        printf("o");     for (int i=0;i<DI;++i) printf(" %.17g", (double)g[t*DI+i]); printf("\n");
    }
    return 0;
}
