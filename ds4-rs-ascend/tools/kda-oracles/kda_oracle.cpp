// Round 454: an ORACLE for kda_block::step that needs no model and no checkpoint.
//
// Runs upstream llama.cpp's public ggml_gated_delta_net_ext on synthetic tensors through the CPU
// backend and writes a case file in the format examples/kda_crosscheck.rs reads. The gate is
// passed as the LOG-DECAY per channel, so both implementations see the same decay and the
// comparison isolates the RECURRENCE rather than the gate's functional form (which rounds
// 448-450 settled separately by reading).
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double frand(unsigned &s) { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffff) / 32768.0 - 1.0; }

int main(int argc, char **argv) {
    const int S = argc > 1 ? atoi(argv[1]) : 4;   // S_v, the head dim
    const int T = argc > 2 ? atoi(argv[2]) : 3;   // n_tokens
    const int H = 1, NS = 1;
    unsigned seed = argc > 3 ? (unsigned)atoi(argv[3]) : 7u;

    std::vector<float> q(S*H*T), k(S*H*T), v(S*H*T), g(S*H*T), beta(1*H*T);
    std::vector<double> qd(S*T), kd(S*T), vd(S*T), dtd(S*T), betad(T);
    const double a_log = 0.4;                      // the softplus branch; see dt below
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < S; ++i) {
            qd[t*S+i] = 0.3 + 0.5*frand(seed);
            kd[t*S+i] = 0.4 + 0.5*frand(seed);
            vd[t*S+i] = -0.2 + 0.6*frand(seed);
            dtd[t*S+i] = -0.5 + 0.8*frand(seed);
            q[t*S*H+i] = (float)qd[t*S+i];
            k[t*S*H+i] = (float)kd[t*S+i];
            v[t*S*H+i] = (float)vd[t*S+i];
            // decay = exp(-exp(a_log) * softplus(dt)); the op applies exp(g), so g = log(decay).
            double sp = dtd[t*S+i] > 20.0 ? dtd[t*S+i] : log1p(exp(dtd[t*S+i]));
            g[t*S*H+i] = (float)(-exp(a_log) * sp);
        }
        betad[t] = 0.3 + 0.2*(t % 3);
        beta[t*H] = (float)betad[t];
    }

    ggml_init_params ip = { (size_t)512*1024*1024, nullptr, false };
    ggml_context *ctx = ggml_init(ip);
    ggml_tensor *tq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, NS);
    ggml_tensor *tk = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, NS);
    ggml_tensor *tv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, NS);
    ggml_tensor *tg = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, H, T, NS);
    ggml_tensor *tb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, H, T, NS);
    ggml_tensor *ts = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S, S, H, NS);
    ggml_tensor *out = ggml_gated_delta_net_ext(ctx, tq, tk, tv, tg, tb, ts,
                                                nullptr, nullptr, nullptr, nullptr, false);
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    memcpy(tq->data, q.data(), q.size()*4);
    memcpy(tk->data, k.data(), k.size()*4);
    memcpy(tv->data, v.data(), v.size()*4);
    memcpy(tg->data, g.data(), g.size()*4);
    memcpy(tb->data, beta.data(), beta.size()*4);
    memset(ts->data, 0, ggml_nbytes(ts));

    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ABORT: the CPU backend refused the op\n");
        return 2;
    }

    const float *o = (const float *)out->data;
    printf("GDN %d %d %.17g\n", S, T, a_log);
    for (int t = 0; t < T; ++t) {
        printf("q");    for (int i=0;i<S;++i) printf(" %.17g", qd[t*S+i]);  printf("\n");
        printf("k");    for (int i=0;i<S;++i) printf(" %.17g", kd[t*S+i]);  printf("\n");
        printf("v");    for (int i=0;i<S;++i) printf(" %.17g", vd[t*S+i]);  printf("\n");
        printf("dt");   for (int i=0;i<S;++i) printf(" %.17g", dtd[t*S+i]); printf("\n");
        printf("beta %.17g\n", betad[t]);
        printf("o");    for (int i=0;i<S;++i) printf(" %.17g", (double)o[t*S*H+i]); printf("\n");
    }
    return 0;
}
