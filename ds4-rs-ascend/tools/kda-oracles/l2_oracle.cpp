// Round 455: an oracle for build_gdn_l2_norm, which is NOT a plain ggml op but a composition:
//   build_gdn_l2_norm(x, eps) = scale(rms_norm(x, eps/n), 1/sqrt(n))     (models.h)
// This file builds that composition with the real ggml ops and prints the result, so the
// algebraic claim in kda_block::l2_norm -- that it collapses to x/sqrt(sum(x^2)+eps) -- is
// checked by NUMBERS rather than by my derivation of it.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double frand(unsigned &s) { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffff) / 32768.0 - 1.0; }

int main(int argc, char **argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 8;
    unsigned seed = argc > 2 ? (unsigned)atoi(argv[2]) : 3u;
    const float eps = 1e-6f;

    std::vector<float> x(n);
    std::vector<double> xd(n);
    for (int i = 0; i < n; ++i) { xd[i] = 0.4 * frand(seed) + (i % 3 == 0 ? 0.02 : 0.5); x[i] = (float)xd[i]; }

    ggml_init_params ip = { (size_t)64*1024*1024, nullptr, false };
    ggml_context *ctx = ggml_init(ip);
    ggml_tensor *tx = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor *r  = ggml_rms_norm(ctx, tx, eps / (float)n);
    ggml_tensor *o  = ggml_scale(ctx, r, 1.0f / sqrtf((float)n));
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    memcpy(tx->data, x.data(), x.size()*4);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) { fprintf(stderr, "ABORT\n"); return 2; }

    const float *od = (const float *)o->data;
    printf("L2 %d %.17g\n", n, (double)eps);
    printf("x"); for (int i=0;i<n;++i) printf(" %.17g", xd[i]); printf("\n");
    printf("o"); for (int i=0;i<n;++i) printf(" %.17g", (double)od[i]); printf("\n");
    return 0;
}
