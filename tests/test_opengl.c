/* Exercise the actual inference call sites without loading a GGUF. */
#include "../ds4.c"

static void check_projection(const char *name, const float *cpu, const float *gpu, size_t count) {
    for (size_t i = 0; i < count; i++) {
        if (!(fabsf(cpu[i] - gpu[i]) <= 5e-5f * (1.0f + fabsf(cpu[i])))) {
            fprintf(stderr, "%s[%zu]: CPU %.9g, OpenGL %.9g\n", name, i, cpu[i], gpu[i]);
            exit(1);
        }
    }
}

static void fill_weights(uint8_t *weights, size_t bytes) {
    for (size_t b = 0; b < bytes / 34; b++) {
        uint8_t *block = weights + 34 * b;
        uint16_t scale = f32_to_f16(((int)(b % 17) - 8) / 4096.0f);
        memcpy(block, &scale, sizeof(scale));
        for (unsigned i = 0; i < 32; i++) block[2 + i] = (uint8_t)(b * 37 + i * 19);
    }
}

/* The tile cache keys immutable weights by address for the context lifetime. */
enum { groups = 3, rank = 23, rows = groups * rank, tokens = 5, max_width = 7168 };
static uint8_t projections[2 * rows * (max_width / 32) * 34];

static void check_shape(ds4_opengl *gl, unsigned width) {
    const unsigned blocks = (width + 31) / 32;
    const unsigned bytes = rows * blocks * 34;
    ds4_model m = {.map = projections, .size = 2 * bytes};
    ds4_tensor a = {.type = DS4_TENSOR_Q8_0, .ndim = 2, .dim = {width, rows},
                    .elements = width * rows, .bytes = bytes};
    ds4_tensor b = a, pair = a;
    b.abs_offset = bytes;
    pair.ndim = 3;
    pair.dim[2] = 2;
    pair.elements *= 2;
    pair.bytes *= 2;

    float *x = xmalloc(tokens * groups * width * sizeof(*x));
    int8_t xq[tokens * blocks * 32];
    float scales[tokens * blocks];
    for (unsigned i = 0; i < tokens * groups * width; i++)
        x[i] = ((int)((i * 43) % 251) - 125) / 131.0f;
    quantize_q8_0_activation_batch(x, xq, scales, tokens, width);
    ds4_cpu_decode_scratch scratch = {
        .q8_cap = tokens * blocks * 32, .q8_xq = xq, .q8_xscale = scales,
    };

    /* Compare the unused tail too, catching accidental full-row writes.
     * A silent fallback to the CPU would otherwise pass every comparison. */
    float cpu[2 * tokens * rows + 1], gpu[2 * tokens * rows + 1];
    float *out;
#define COMPARE(call) do {                                                       \
        memset(cpu, 0, sizeof(cpu));                                              \
        memset(gpu, 0, sizeof(gpu));                                              \
        uint64_t before = ds4_opengl_dispatches(gl);                              \
        m.opengl = NULL; out = cpu; call;                                         \
        if (ds4_opengl_dispatches(gl) != before) ds4_die("CPU dispatched GL");    \
        m.opengl = gl; out = gpu; call;                                           \
        if (ds4_opengl_dispatches(gl) <= before) ds4_die("no GL dispatch: " #call); \
        check_projection(#call, cpu, gpu, sizeof(cpu) / sizeof(*cpu));             \
    } while (0)
    COMPARE(matvec_q8_0_prequant(out, &m, &a, xq, scales));
    COMPARE(matvec_q8_0_rows_prequant(out, &m, &a, xq, scales, 3, rows - 4));
    COMPARE(matvec_q8_0_3d_slice_prequant(out, &m, &pair, xq, scales, 1));
    COMPARE(matvec_q8_0_pair_prequant(out, out + rows, &m, &a, &b, xq, scales));
    COMPARE(matmul_q8_0_batch_prequant(out, &m, &a, xq, scales, tokens));
    COMPARE(matmul_q8_0_pair_batch_prequant(out, out + rows * tokens, &m, &a, &b, xq, scales, tokens));
    COMPARE(matvec_q8_0_grouped_rows(out, &m, &a, x, groups, width, rank));
    COMPARE(matmul_q8_0_grouped_batch(out, &m, &a, x, tokens, groups, width, rank));
    COMPARE(matvec_q8_0_grouped_rows_decode_scratch(out, &m, &a, x, groups, width, rank, &scratch));
#undef COMPARE
    free(x);
}

/* Use a nonzero row offset and a short final tile in the 32 KiB test build. */
static void check_qwen4_bf16(ds4_opengl *gl) {
    enum { width = 2048, first = 3, count = 37, total = first + count };
    static uint16_t weights[total * width];
    float x[width], cpu[count + 1] = {0}, gpu[count + 1] = {0};
    for (int i = 0; i < total * width; i++) {
        float value = ((i * 37) % 509 - 254) / 8192.0f;
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        weights[i] = (uint16_t)(bits >> 16);
    }
    for (int i = 0; i < width; i++) x[i] = ((i * 43) % 251 - 125) / 131.0f;
    ds4_model m = {.map = (const uint8_t *)weights, .size = sizeof(weights)};
    ds4_tensor w = {.type = DS4_TENSOR_BF16, .ndim = 2, .dim = {width, total},
                    .elements = width * total, .bytes = sizeof(weights)};
    uint64_t before = ds4_opengl_dispatches(gl);
    qwen4_ref_matvec_rows(&m, &w, first, count, x, cpu);
    if (ds4_opengl_dispatches(gl) != before) ds4_die("CPU dispatched GL for BF16");
    m.opengl = gl;
    qwen4_ref_matvec_rows(&m, &w, first, count, x, gpu);
    if (ds4_opengl_dispatches(gl) <= before) ds4_die("no GL dispatch for Qwen4 BF16");
    check_projection("Qwen4 BF16", cpu, gpu, count + 1);
}

/* Keep the Flash embedding and output path but skip the transformer blocks. */
static void check_session(ds4_opengl *gl) {
    enum { width = 256, vocab = 7, hc = 4 };
    const ds4_shape saved = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_FLASH;
    g_ds4_shape.n_layer = 0;
    g_ds4_shape.n_embd = width;
    g_ds4_shape.n_vocab = vocab;
    typedef struct {
        float gain[width];
        uint16_t embedding[vocab * width], head[hc * hc * width];
        uint8_t output[vocab * (width / 32) * 34];
    } fixture;
    static fixture data;
    for (int i = 0; i < width; i++) data.gain[i] = 1;
    for (int i = 0; i < vocab * width; i++) data.embedding[i] = f32_to_f16((i % 31 - 15) / 16.f);
    fill_weights(data.output, sizeof(data.output));
    ds4_tensor gain = {.type = DS4_TENSOR_F32, .ndim = 1, .dim = {width}, .bytes = sizeof(data.gain)};
    ds4_tensor emb = {.type = DS4_TENSOR_F16, .ndim = 2, .dim = {width, vocab},
                      .abs_offset = offsetof(fixture, embedding), .bytes = sizeof(data.embedding)};
    ds4_tensor head = {.type = DS4_TENSOR_F16, .ndim = 2, .dim = {hc * width, hc},
                       .abs_offset = offsetof(fixture, head), .bytes = sizeof(data.head)};
    ds4_tensor output = {.type = DS4_TENSOR_Q8_0, .ndim = 2, .dim = {width, vocab},
                         .abs_offset = offsetof(fixture, output), .bytes = sizeof(data.output)};
    ds4_engine *e = xcalloc(1, sizeof(*e));
    e->model = (ds4_model){.map = (const uint8_t *)&data, .size = sizeof(data)};
    e->weights = (ds4_weights){.token_embd = &emb, .output_hc_fn = &head, .output_hc_scale = &gain,
                              .output_hc_base = &gain, .output_norm = &gain, .output = &output};
    ds4_tokens prompt = {.v = (int[]){1, 2}, .len = 2};
    float logits[2][2][vocab];
    for (int gpu = 0; gpu < 2; gpu++) {
        e->backend = gpu ? DS4_BACKEND_OPENGL : DS4_BACKEND_CPU;
        e->model.opengl = gpu ? gl : NULL;
        ds4_session *s = NULL;
        if (ds4_session_create(&s, e, 8)) ds4_die("failed to create host session");
        for (int step = 0; step < 2; step++) {
            uint64_t before = ds4_opengl_dispatches(gl);
            char err[128] = {0};
            if (step ? ds4_session_eval(s, 3, err, sizeof(err))
                     : ds4_session_sync(s, &prompt, err, sizeof(err))) ds4_die(err);
            if (ds4_session_pos(s) != 2 + step ||
                ds4_session_copy_logits(s, logits[gpu][step], vocab) != vocab ||
                (ds4_opengl_dispatches(gl) > before) != gpu) ds4_die("unexpected host session state");
            if (gpu) check_projection(step ? "decode" : "prefill", logits[0][step], logits[1][step], vocab);
        }
        ds4_session_free(s);
    }
    if (!memcmp(logits[0][0], logits[0][1], sizeof(logits[0][0]))) ds4_die("unchanged test logits");
    free(e);
    g_ds4_shape = saved;
}

static void *check_worker(void *arg) {
    check_shape(arg, 4096);
    check_shape(arg, max_width);
    return NULL;
}

int main(void) {
    fill_weights(projections, sizeof(projections));
    ds4_opengl *gl = ds4_opengl_open();
    if (!gl) return 1;
    /* Three 34-byte blocks per row, odd row count, partial last block. */
    check_shape(gl, 95);
    pthread_t worker;
    if (pthread_create(&worker, NULL, check_worker, gl) || pthread_join(worker, NULL))
        ds4_die("OpenGL worker test failed");
    check_qwen4_bf16(gl);
    check_shape(gl, 32);
    check_session(gl);
    printf("OpenGL Q8_0 and BF16 parity passed (%" PRIu64 " dispatches)\n", ds4_opengl_dispatches(gl));
    ds4_opengl_close(gl);
    ds4_threads_shutdown();
    return 0;
}
