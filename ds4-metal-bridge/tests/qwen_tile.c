/* Exercise ds4_opengl.c on a 1 MiB sample of Qwen4 output.weight, not a session. */
#include "ds4_opengl.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { WIDTH = 2048, ROWS = 256 };
static uint16_t weights[ROWS][WIDTH];

static float bf16_to_float(uint16_t word) {
    uint32_t bits = (uint32_t)word << 16;
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int check_tile(ds4_opengl *gl) {
    float x[WIDTH], y[2][ROWS];
    uint32_t state = 0x12345678;
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < WIDTH; ++i) {
            state = state * 1664525u + 1013904223u;
            x[i] = ((int)(state >> 8) - 8388608) / 8388608.0f;
        }
        /* The second pass reuses the same immutable tile, with a different x. */
        for (int row = 0; row < ROWS; ++row) y[pass][row] = NAN;
        if (!ds4_opengl_bf16(gl, y[pass], &weights[0][0], x, WIDTH, ROWS) ||
            ds4_opengl_dispatches(gl) != (uint64_t)(pass + 1)) {
            fprintf(stderr, "Qwen4 tile dispatch %d failed\n", pass + 1);
            return EXIT_FAILURE;
        }
        double max_abs = 0.0, sum_sq = 0.0;
        for (int row = 0; row < ROWS; ++row) {
            double reference = 0.0;
            for (int j = 0; j < WIDTH; ++j)
                reference += (double)bf16_to_float(weights[row][j]) * (double)x[j];
            double error = fabs((double)y[pass][row] - reference);
            if (!isfinite(error) || error > 1e-6 * (1.0 + fabs(reference))) {
                fprintf(stderr, "Qwen4 tile pass %d row %d: CPU %.12g, GL %.9g\n",
                        pass + 1, row, reference, y[pass][row]);
                return EXIT_FAILURE;
            }
            if (error > max_abs) max_abs = error;
            sum_sq += error * error;
        }
        printf("Qwen4 output.weight BF16 %dx%d pass %d: max_abs=%.9g rms=%.9g\n",
               ROWS, WIDTH, pass + 1, max_abs, sqrt(sum_sq / ROWS));
    }
    if (!memcmp(y[0], y[1], sizeof(y[0]))) {
        fprintf(stderr, "Qwen4 tile returned identical outputs for different vectors\n");
        return EXIT_FAILURE;
    }
    printf("Qwen4 tile passed: %d outputs compared to CPU FP64, 2 dispatches\n", 2 * ROWS);
    return EXIT_SUCCESS;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: qwen_tile TILE_PATH\n");
        return EXIT_FAILURE;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) {
        perror(argv[1]);
        return EXIT_FAILURE;
    }
    int valid = fread(weights, 1, sizeof(weights), f) == sizeof(weights) &&
                fgetc(f) == EOF && !ferror(f);
    fclose(f);
    if (!valid) {
        fprintf(stderr, "expected exactly %zu bytes of BF16 weights\n", sizeof(weights));
        return EXIT_FAILURE;
    }
    ds4_opengl *gl = ds4_opengl_open();
    if (!gl) return EXIT_FAILURE;
    int result = check_tile(gl);
    ds4_opengl_close(gl);
    return result;
}
