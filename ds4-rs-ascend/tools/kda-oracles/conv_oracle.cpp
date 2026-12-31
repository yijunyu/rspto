// Round 456: an oracle for ggml_ssm_conv, the last piece of the KDA block without one.
// sx is [d_conv-1+n_t, d_inner, n_s] with TIME contiguous; weights are [d_conv, d_inner].
// Prints the ggml-order taps and the output so the tap-order convention is settled by numbers.
#include "ggml.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static double frand(unsigned &s) { s = s * 1664525u + 1013904223u; return ((s >> 8) & 0xffff) / 32768.0 - 1.0; }

int main(int argc, char **argv) {
    const int C = argc > 1 ? atoi(argv[1]) : 3;     // d_inner (channels)
    const int T = argc > 2 ? atoi(argv[2]) : 5;     // tokens
    unsigned seed = argc > 3 ? (unsigned)atoi(argv[3]) : 13u;
    const int NC = 4;                                // d_conv

    std::vector<float> sx((NC-1+T)*C), w(NC*C);
    std::vector<double> xd(T*C), wd(NC*C);
    for (int c = 0; c < C; ++c) {
        for (int j = 0; j < NC; ++j) { wd[c*NC+j] = 0.3*frand(seed) + 0.2; w[c*NC+j] = (float)wd[c*NC+j]; }
        for (int p = 0; p < NC-1; ++p) sx[c*(NC-1+T) + p] = 0.0f;   // zero history: isolates tap ORDER
        for (int t = 0; t < T; ++t) {
            xd[t*C+c] = 0.5*frand(seed) + 0.1;
            sx[c*(NC-1+T) + (NC-1) + t] = (float)xd[t*C+c];
        }
    }

    ggml_init_params ip = { (size_t)64*1024*1024, nullptr, false };
    ggml_context *ctx = ggml_init(ip);
    ggml_tensor *tsx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, NC-1+T, C, 1);
    ggml_tensor *tw  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, NC, C);
    ggml_tensor *out = ggml_ssm_conv(ctx, tsx, tw);
    ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    memcpy(tsx->data, sx.data(), sx.size()*4);
    memcpy(tw->data,  w.data(),  w.size()*4);
    if (ggml_graph_compute_with_ctx(ctx, gf, 1) != GGML_STATUS_SUCCESS) { fprintf(stderr, "ABORT\n"); return 2; }

    const float *od = (const float *)out->data;   // [d_inner, n_t, n_s]
    printf("CONV4 %d %d\n", C, T);
    for (int c = 0; c < C; ++c) {
        printf("w"); for (int j=0;j<NC;++j) printf(" %.17g", wd[c*NC+j]); printf("\n");
    }
    for (int t = 0; t < T; ++t) {
        printf("x"); for (int c=0;c<C;++c) printf(" %.17g", xd[t*C+c]); printf("\n");
        printf("o"); for (int c=0;c<C;++c) printf(" %.17g", (double)od[t*C+c]); printf("\n");
    }
    return 0;
}
