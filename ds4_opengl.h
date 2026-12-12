#ifndef DS4_OPENGL_H
#define DS4_OPENGL_H

#include <stdbool.h>
#include <stdint.h>

typedef struct ds4_opengl ds4_opengl;

ds4_opengl *ds4_opengl_open(void);
void ds4_opengl_close(ds4_opengl *gl);
uint64_t ds4_opengl_dispatches(const ds4_opengl *gl);

/* Immutable GGUF rows [groups, rank, blocks, 34]. The host supplies padded
 * Q8 activations and their scales in [tokens, groups, blocks] order.
 * On failure the caller must recompute the entire output on the CPU. */
bool ds4_opengl_q8_0(ds4_opengl *gl, float *out, const uint8_t *weights,
                     const int8_t *xq, const float *scales, uint64_t blocks,
                     uint64_t groups, uint64_t rank, uint64_t tokens);

/* The BF16 input and output are compact arrays of token-major vectors. */
#define DS4_OPENGL_BATCH 64u
bool ds4_opengl_bf16_batch(ds4_opengl *gl, float *out, const uint16_t *weights,
                           const float *x, uint64_t width, uint64_t rows, uint64_t tokens);

/* Dense BF16 rows [rows, width] multiplied by one F32 input vector. */
bool ds4_opengl_bf16(ds4_opengl *gl, float *out, const uint16_t *weights,
                     const float *x, uint64_t width, uint64_t rows);

#endif
