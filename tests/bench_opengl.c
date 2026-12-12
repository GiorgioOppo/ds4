/* Warm, synchronous projection latency including activation upload and readback. */
#define _POSIX_C_SOURCE 200809L
#include "../ds4_opengl.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { rows = 2048, prefill = 8, max_width = 7168, bf_width = 4096, samples = 9, warmups = 2 };
static uint16_t bf16[rows * bf_width];
static uint8_t q8[rows * (max_width / 32) * 34];
static float x[prefill * bf_width], scales[prefill * (max_width / 32)], out[rows * prefill];
static int8_t xq[prefill * max_width];

static unsigned random_byte(void) {
    static uint32_t state = 17;
    state = state * 1664525u + 1013904223u;
    return state >> 24;
}

static void fill_inputs(void) {
    for (unsigned i = 0; i < rows * bf_width; i++) {
        unsigned b = random_byte();
        bf16[i] = 0x3c00 | ((b & 128) << 8) | (b & 127);
    }
    for (unsigned i = 0; i < bf_width; i++) x[i] = ((int)random_byte() - 128) / 128.f;
    for (unsigned i = 0; i < sizeof(q8); i += 34) {
        q8[i] = 0;
        q8[i + 1] = 0x1c; /* FP16 1/256 */
        for (unsigned j = 2; j < 34; j++) q8[i + j] = random_byte();
    }
    for (unsigned i = 0; i < sizeof(xq); i++) xq[i] = (int)random_byte() - 128;
    for (unsigned i = 0; i < sizeof(xq) / 32; i++) scales[i] = 1.f / 128;
    /* Extend the BF16 input without changing the single-token and Q8_0 fixtures. */
    for (unsigned i = bf_width; i < prefill * bf_width; i++) x[i] = ((int)random_byte() - 128) / 128.f;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

enum projection { BF16, BF16_BATCH, Q8_0 };

static void bench(ds4_opengl *gl, enum projection op, unsigned width, unsigned tokens) {
    double times[samples];
    memset(out, 0, sizeof(out));
    uint64_t before = ds4_opengl_dispatches(gl);
    for (int i = -warmups; i < samples; i++) {
        double start = now();
        if (op == Q8_0) {
            if (!ds4_opengl_q8_0(gl, out, q8, xq, scales, width / 32, 1, rows, tokens)) exit(1);
        } else if (op == BF16_BATCH) {
            if (!ds4_opengl_bf16_batch(gl, out, bf16, x, width, rows, tokens)) exit(1);
        } else {
            for (unsigned t = 0; t < tokens; t++)
                if (!ds4_opengl_bf16(gl, out + t * rows, bf16, x + t * width, width, rows)) exit(1);
        }
        if (i >= 0) times[i] = now() - start;
    }
    uint64_t calls = (ds4_opengl_dispatches(gl) - before) / (samples + warmups);
    qsort(times, samples, sizeof(double), compare);
    double seconds = times[samples / 2], checksum = 0;
    for (unsigned i = 0; i < rows * tokens; i++) checksum += out[i];

    /* Spot-check the last row of each token outside the timed interval. */
    for (unsigned t = 0; t < tokens; t++) {
        double expected = 0;
        for (unsigned i = 0; i < width; i++) {
            unsigned k = (rows - 1) * width + i;
            if (op == Q8_0) {
                int8_t w = (int8_t)q8[k / 32 * 34 + 2 + k % 32];
                expected += w * xq[t * width + i] / 32768.0;
            } else {
                uint32_t bits = (uint32_t)bf16[k] << 16;
                float w;
                memcpy(&w, &bits, sizeof(w));
                expected += (double)w * x[t * width + i];
            }
        }
        if (!isfinite(checksum) || fabs(expected - out[(t + 1) * rows - 1]) > 5e-5 * (1 + fabs(expected))) {
            fprintf(stderr, "OpenGL benchmark projection mismatch at token %u\n", t);
            exit(1);
        }
    }
    const char *name = tokens > 1 ? "BF16 loop" : "BF16";
    if (op == BF16_BATCH) name = "BF16 batch";
    if (op == Q8_0) name = "Q8_0";
    printf("%-10s rows=%u width=%u tokens=%u dispatches=%" PRIu64 " median=%.3f ms %.2f GMAC/s checksum=%.9g\n",
           name, rows, width, tokens, calls, seconds * 1e3,
           (double)rows * width * tokens / seconds * 1e-9, checksum);
}

int main(void) {
    ds4_opengl *gl = ds4_opengl_open();
    if (!gl) return 1;
    fill_inputs();
    bench(gl, BF16, 2048, 1);
    bench(gl, BF16, 4096, 1);
    bench(gl, BF16, 2048, prefill);
    bench(gl, BF16_BATCH, 2048, prefill);
    bench(gl, Q8_0, 4096, 1);
    bench(gl, Q8_0, 7168, 1);
    bench(gl, Q8_0, 4096, prefill);
    bench(gl, Q8_0, 7168, prefill);
    ds4_opengl_close(gl);
    return 0;
}
