#ifndef DS4_OPENGL_STATE_H
#define DS4_OPENGL_STATE_H

/* Qwen4 Gated DeltaNet. conv is [tokens][2*key_heads + value_heads][dim].
 * controls holds (decay, beta) pairs in token-major order. State is
 * [value_heads][dim][dim] and is updated only on success. */
bool ds4_opengl_gdn(ds4_opengl *gl, float *out, float *state, const float *conv,
                    const float *controls, uint32_t key_heads, uint32_t value_heads,
                    uint32_t dim, uint32_t tokens);

/* Dense causal prefix only. qg interleaves one query and one gate per head.
 * The caller applies the output gate and supplies already rotated Q and K. */
bool ds4_opengl_attention(ds4_opengl *gl, float *out, const float *qg, const float *keys,
                          const float *values, uint32_t heads, uint32_t kv_heads,
                          uint32_t dim, uint32_t pos, uint32_t tokens);

#endif
