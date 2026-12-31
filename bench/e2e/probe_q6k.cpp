// Offline three-stage probe: run ggml's OWN Q6_K dequant, Q8_K activation
// quantiser and vec_dot on exactly the bytes the engine's engram rung consumes,
// so a disagreement can be attributed to ONE stage instead of to the decode.
//
// What it established (round 239, blk.1.engram_kv at position 0):
//   stage 1  our Q6_K dequant is BIT-IDENTICAL to ggml's to_float (0 of 6144)
//   stage 2  our Q8_K activation differs in exactly 3 of 6144 values
//   stage 3  ggml's integer vec_dot and a plain f64 dot of the same two arrays
//            agree to 5e-8 relative, so the dot is not where engines diverge
// The three stage-2 values were the whole 1298.6 ppm of engram_kv-1: ggml's
// nearest_int(iscale*x) compiles to an FMA, so a product that rounds to exactly
// k + 0.5 in f32 is k + 0.5 + 1e-6 when fused, and the tie breaks the other way.
//
// Build (on the host that holds llama.cpp, from its root):
//   c++ -O2 -I ggml/include probe_q6k.cpp -L build/bin -lggml-base -lggml-cpu -lm \
//      -Wl,-rpath,$PWD/build/bin -o /root/probe_q6k
// Inputs: q6k_extract.py writes the weight bytes; DS4_DUMP_ENGRAM_BIN=<prefix>
// makes the engine write <prefix>rows-<L>.bin and <prefix>wdq-<L>.bin.
//
// Round 239: run ggml's OWN Q6_K dequant, Q8_K activation quantiser and
// vec_dot on exactly the bytes this engine's engram rung consumes, so each
// stage can be compared separately. Links against the host's built ggml.
#include "ggml.h"
#include "ggml-cpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Declared here rather than via ggml's internal headers: the question is whether
// the PUBLISHED generic algorithm and the arch-dispatched one this host actually
// ran agree bit for bit, so both symbols are called directly.
extern "C" {
void ggml_vec_dot_q6_K_q8_K(int n, float * s, size_t bs, const void * vx, size_t bx,
                            const void * vy, size_t by, int nrc);
void ggml_vec_dot_q6_K_q8_K_generic(int n, float * s, size_t bs, const void * vx, size_t bx,
                                    const void * vy, size_t by, int nrc);
void quantize_row_q8_K_generic(const float * x, void * y, long long k);
}

static void * slurp(const char * path, size_t * n) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    void * p = malloc(sz);
    if (fread(p, 1, sz, f) != (size_t) sz) { fprintf(stderr, "short read %s\n", path); exit(1); }
    fclose(f);
    *n = (size_t) sz;
    return p;
}

int main(int argc, char ** argv) {
    const int n = 6144;          // ENGRAM_COLS * ENGRAM_DIM, the dot length
    // Rows for the STAGE-5 sweep (how far ggml's two implementations of the same
    // dot can differ). The stages that compare against OUR dumped weight are
    // capped at the three rows the engine dumps.
    const int R = argc > 4 ? atoi(argv[4]) : 3;
    const int RW = R < 3 ? R : 3;
    const size_t q6_row = 24 * 210;   // 24 super-blocks of block_q6_K
    ggml_cpu_init();

    size_t nq = 0, nr = 0, nw = 0;
    unsigned char * q6 = (unsigned char *) slurp(argc > 1 ? argv[1] : "/root/q6k_rows.bin", &nq);
    float * rows = (float *) slurp(argc > 2 ? argv[2] : "/root/engram_probe_rows-1.bin", &nr);
    float * ourw = (float *) slurp(argc > 3 ? argv[3] : "/root/engram_probe_wdq-1.bin", &nw);
    printf("bytes: q6=%zu (expect %zu) rows=%zu (expect %zu) ourw=%zu (expect %zu)\n",
           nq, q6_row * (size_t) R, nr, (size_t) n * 4, nw, (size_t) n * RW * 4);

    const struct ggml_type_traits     * t6 = ggml_get_type_traits(GGML_TYPE_Q6_K);
    const struct ggml_type_traits_cpu * c6 = ggml_get_type_traits_cpu(GGML_TYPE_Q6_K);
    const struct ggml_type_traits_cpu * c8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    printf("Q6_K: type_size=%zu blck=%lld vec_dot_type=%s\n",
           t6->type_size, (long long) t6->blck_size,
           ggml_get_type_traits(c6->vec_dot_type)->type_name);

    // Stage 1: the weight dequant, bit for bit.
    float * ref = (float *) malloc(sizeof(float) * n);
    for (int r = 0; r < RW; r++) {
        t6->to_float(q6 + (size_t) r * q6_row, ref, n);
        size_t diff = 0; double maxd = 0;
        for (int i = 0; i < n; i++) {
            float a = ref[i], b = ourw[(size_t) r * n + i];
            if (memcmp(&a, &b, 4) != 0) {
                diff++;
                double d = fabs((double) a - (double) b);
                if (d > maxd) maxd = d;
            }
        }
        printf("stage1 row %d: f32 differing from ours = %zu of %d, max|diff| = %.9g"
               "   ggml[0..3] = %.9g %.9g %.9g   ours[0..3] = %.9g %.9g %.9g\n",
               r, diff, n, maxd, ref[0], ref[1], ref[2],
               ourw[(size_t) r * n + 0], ourw[(size_t) r * n + 1], ourw[(size_t) r * n + 2]);
    }

    // Stage 2: the activation quantiser, with its per-block scale.
    size_t q8sz = ggml_row_size(GGML_TYPE_Q8_K, n);
    void * q8 = malloc(q8sz);
    c8->from_float(rows, q8, n);
    printf("stage2 q8_K row size = %zu (expect 24*292 = 7008)\n", q8sz);
    for (int b = 0; b < 3; b++) {
        float d; memcpy(&d, (char *) q8 + (size_t) b * 292, 4);
        const signed char * qs = (const signed char *) ((char *) q8 + (size_t) b * 292 + 4);
        printf("stage2 block %d: d = %.9g  qs[0..5] = %d %d %d %d %d\n",
               b, d, qs[0], qs[1], qs[2], qs[3], qs[4]);
    }

    // Stage 3: ggml's own dot, on ggml's own quantised activation.
    for (int r = 0; r < RW; r++) {
        float s = 0;
        c6->vec_dot(n, &s, 0, q6 + (size_t) r * q6_row, 0, q8, 0, 1);
        printf("stage3 ggml vec_dot row %d = %.9g\n", r, s);
    }

    // Stage 4: the SAME dot computed plainly from the dequantised arrays, to tell
    // a disagreement between two routines apart from a disagreement about which
    // bytes hold which row. ggml's vec_dot and this loop consume exactly the same
    // two arrays, so they can only differ in arithmetic -- if they differ by more
    // than rounding, one of them is not computing this dot.
    float * adq = (float *) malloc(sizeof(float) * n);
    for (int b = 0; b < n / 256; b++) {
        float d; memcpy(&d, (char *) q8 + (size_t) b * 292, 4);
        const signed char * qs = (const signed char *) ((char *) q8 + (size_t) b * 292 + 4);
        for (int i = 0; i < 256; i++) adq[b * 256 + i] = d * (float) qs[i];
    }
    printf("stage4 activation: rows[0..3] = %.9g %.9g %.9g   dequantised q8_K[0..3] = %.9g %.9g %.9g\n",
           rows[0], rows[1], rows[2], adq[0], adq[1], adq[2]);
    // Stage 5: the generic algorithm against the one that ran, and the generic
    // quantiser against the one that ran. If either pair disagrees, "bit-exact
    // with llama.cpp" means one build on one ISA, not the published algorithm.
    {
        void * q8g = malloc(q8sz);
        quantize_row_q8_K_generic(rows, q8g, n);
        printf("stage5 q8_K generic vs dispatched: %s\n",
               memcmp(q8g, q8, q8sz) == 0 ? "IDENTICAL" : "DIFFER");
        int same = 0;
        double worst = 0;
        int worst_row = -1;
        for (int r = 0; r < R; r++) {
            float sd = 0, sg = 0;
            ggml_vec_dot_q6_K_q8_K        (n, &sd, 0, q6 + (size_t) r * q6_row, 0, q8, 0, 1);
            ggml_vec_dot_q6_K_q8_K_generic(n, &sg, 0, q6 + (size_t) r * q6_row, 0, q8, 0, 1);
            if (sd == sg) same++;
            double rel = fabs((double) sd - (double) sg) / fmax(fabs((double) sd), 1e-12);
            if (rel > worst) { worst = rel; worst_row = r; }
            if (r < 3) {
                printf("stage5 row %d: dispatched = %.9g  generic = %.9g  %s\n",
                       r, sd, sg, sd == sg ? "IDENTICAL" : "DIFFER");
            }
        }
        printf("stage5 over %d rows: %d identical, worst relative difference %.3g ppm (row %d)\n",
               R, same, 1e6 * worst, worst_row);
        free(q8g);
    }

    { FILE * g = fopen("/root/ggml_adq.bin", "wb");
      if (g) { fwrite(adq, 4, n, g); fclose(g); printf("stage4 wrote /root/ggml_adq.bin\n"); } }
    for (int r = 0; r < RW; r++) {
        double acc = 0;
        for (int i = 0; i < n; i++) acc += (double) ourw[(size_t) r * n + i] * (double) adq[i];
        printf("stage4 plain f64 dot row %d = %.9g\n", r, acc);
    }
    return 0;
}
