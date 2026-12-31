//
// Dequantise ONE block with ggml's own reader, for comparison against
// engine_core's. ggml is the definition of these formats; comparing two of our
// own copies proves they agree with each other, which is a weaker claim.
//
// The prototypes are declared here rather than included from ggml-quants.h so
// this builds against a llama.cpp tree without its internal headers on the
// include path. They are exported by libggml-base.so (verify with
// `nm -D libggml-base.so | grep dequantize_row_`).
//
//   cc -O2 -o dequant_oracle dequant_oracle.c \
//      -L<llama.cpp>/build/bin -lggml-base -Wl,-rpath,<llama.cpp>/build/bin
//
// usage: dequant_oracle <q2_K|iq1_s|q4_K|q8_0|mxfp4> <raw-block.bin> <n-weights> <out.f32>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void dequantize_row_q2_K(const void *x, float *y, int64_t k);
void dequantize_row_iq1_s(const void *x, float *y, int64_t k);
void dequantize_row_q4_K(const void *x, float *y, int64_t k);
void dequantize_row_q8_0(const void *x, float *y, int64_t k);
void dequantize_row_mxfp4(const void *x, float *y, int64_t k);

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr,
                "usage: %s <q2_K|iq1_s|q4_K|q8_0|mxfp4> <raw.bin> <n-weights> <out.f32>\n",
                argv[0]);
        return 2;
    }
    const char *type = argv[1];
    const long n = atol(argv[3]);
    if (n <= 0) {
        fprintf(stderr, "n-weights must be positive\n");
        return 2;
    }

    FILE *in = fopen(argv[2], "rb");
    if (!in) {
        perror(argv[2]);
        return 1;
    }
    fseek(in, 0, SEEK_END);
    long sz = ftell(in);
    fseek(in, 0, SEEK_SET);
    unsigned char *raw = malloc((size_t)sz);
    if (!raw || fread(raw, 1, (size_t)sz, in) != (size_t)sz) {
        fprintf(stderr, "short read on %s\n", argv[2]);
        return 1;
    }
    fclose(in);

    float *y = calloc((size_t)n, sizeof(float));
    if (!y) {
        return 1;
    }

    if (strcmp(type, "q2_K") == 0) {
        dequantize_row_q2_K(raw, y, n);
    } else if (strcmp(type, "iq1_s") == 0) {
        dequantize_row_iq1_s(raw, y, n);
    } else if (strcmp(type, "q4_K") == 0) {
        dequantize_row_q4_K(raw, y, n);
    } else if (strcmp(type, "q8_0") == 0) {
        dequantize_row_q8_0(raw, y, n);
    } else if (strcmp(type, "mxfp4") == 0) {
        dequantize_row_mxfp4(raw, y, n);
    } else {
        fprintf(stderr, "unknown type %s\n", type);
        return 2;
    }

    FILE *out = fopen(argv[4], "wb");
    if (!out) {
        perror(argv[4]);
        return 1;
    }
    if (fwrite(y, sizeof(float), (size_t)n, out) != (size_t)n) {
        fprintf(stderr, "short write on %s\n", argv[4]);
        return 1;
    }
    fclose(out);
    free(raw);
    free(y);
    return 0;
}
