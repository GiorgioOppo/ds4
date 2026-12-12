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
enum { groups = 3, rank = 23, rows = groups * rank, max_width = 7168 };
static uint8_t projections[2 * rows * 257 * 34];

static void check_shape(ds4_opengl *gl, unsigned width, unsigned tokens) {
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
    /* Reuse the batch buffers as grouped decode scratch after the batch tests. */
    const unsigned capacity = (tokens > groups ? tokens : groups) * blocks;
    int8_t xq[capacity * 32];
    float scales[capacity];
    for (unsigned i = 0; i < tokens * groups * width; i++)
        x[i] = ((int)((i * 43) % 251) - 125) / 131.0f;
    quantize_q8_0_activation_batch(x, xq, scales, tokens, width);
    ds4_cpu_decode_scratch scratch = {
        .q8_cap = sizeof(xq), .q8_xq = xq, .q8_xscale = scales,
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
    enum { first = 3, count = 37, total = first + count };
    const unsigned widths[] = {1, 127, 128, 129, 130, 2048, 2049, 4096, max_width};
    static uint16_t weights[total * max_width];
    float x[max_width];
    for (int i = 0; i < total * max_width; i++) {
        float value = ((i * 37) % 509 - 254) / 8192.0f;
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        weights[i] = (uint16_t)(bits >> 16);
    }
    for (int i = 0; i < max_width; i++) x[i] = ((i * 43) % 251 - 125) / 131.0f;
    ds4_model m = {.map = (const uint8_t *)weights, .size = sizeof(weights)};
    for (size_t i = 0; i < sizeof(widths) / sizeof(*widths); i++) {
        const unsigned width = widths[i];
        float cpu[count + 1] = {0}, gpu[count + 1] = {0};
        ds4_tensor w = {.type = DS4_TENSOR_BF16, .ndim = 2, .dim = {width, total},
                        .elements = width * total, .bytes = width * total * sizeof(*weights)};
        uint64_t before = ds4_opengl_dispatches(gl);
        m.opengl = NULL;
        qwen4_ref_matvec_rows(&m, &w, first, count, x, cpu);
        if (ds4_opengl_dispatches(gl) != before) ds4_die("CPU dispatched GL for BF16");
        if (width == 2048) {
            m.opengl = gl;
            qwen4_ref_matvec_rows(&m, &w, first, count, x, gpu);
        } else if (!ds4_opengl_bf16(gl, gpu, weights + first * width, x, width, count)) {
            ds4_die("BF16 projection failed");
        }
        if (ds4_opengl_dispatches(gl) <= before) ds4_die("no GL dispatch for Qwen4 BF16");
        check_projection("Qwen4 BF16", cpu, gpu, count + 1);
    }

    /* The 32 KiB test build splits 65 odd-width vectors at 64 and
     * splits 2048-wide vectors at four, with eight output rows per tile. */
    const unsigned batch_widths[] = {127, 2048};
    for (unsigned i = 0; i < 2; i++) {
        const unsigned width = batch_widths[i], nt = i ? 9 : 65;
        float *input = xmalloc(nt * width * sizeof(float));
        float *single = xmalloc(nt * count * sizeof(float));
        float *gpu = xmalloc(nt * count * sizeof(float));
        for (unsigned j = 0; j < nt * width; j++) input[j] = x[j % max_width];
        const uint16_t *w = weights + first * width;
        for (unsigned t = 0; t < nt; t++)
            if (!ds4_opengl_bf16(gl, single + t * count, w, input + t * width, width, count))
                ds4_die("single BF16 projection failed");
        const uint64_t before = ds4_opengl_dispatches(gl);
        if (!ds4_opengl_bf16_batch(gl, gpu, w, input, width, count, nt) ||
            ds4_opengl_dispatches(gl) - before != (i ? 15u : 2u))
            ds4_die("incorrect BF16 batch tiling");
        check_projection("batched BF16", single, gpu, nt * count);
        free(gpu); free(single); free(input);
    }

    /* Both the product and accumulation need more than F32 precision.
     * The exact results are 2^30 + 1 - 2^30 and 129 * ((2^24 - 1) - 2^24). */
    static const uint16_t cancel[2 * 2048] = {
        [0] = 0x3f80, [1] = 0x3f80, [2047] = 0x3f80,
        [2048 + 2] = 0x4301, [2048 + 3] = 0xc301,
    };
    const float input[2048] = {0x1p30f, 1, 16777215, 16777216, [2047] = -0x1p30f};
    float result[2];
    if (!ds4_opengl_bf16(gl, result, cancel, input, 2048, 2) ||
        result[0] != 1 || result[1] != -129) ds4_die("BF16 lost precision under cancellation");
}

/* Three distinct active experts, one unused, a repeated route and a different
 * top-k order. In the 32 KiB test build each tile holds exactly one expert. */
static void check_qwen4_moe(ds4_opengl *gl) {
    if (getenv("DS4_METAL_SOCKET")) return;
    enum { E = 512, F = 256, NE = 4, K = 2, NT = 3, bytes = E * F / 256 * 144 * NE };
    const ds4_shape saved = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_QWEN4_35B;
    g_ds4_shape.n_embd = E;
    g_ds4_shape.n_ff_exp = F;
    g_ds4_shape.n_expert = NE;
    g_ds4_shape.n_expert_used = K;
    typedef struct {
        uint8_t weights[3 * bytes];
        float router[E * NE], shared[E * F];
    } fixture;
    static fixture data;
    for (unsigned b = 0; b < sizeof(data.weights) / 144; b++) {
        uint8_t *p = data.weights + b * 144;
        const uint16_t scale[2] = {f32_to_f16((1 + b%7) / 65536.f), f32_to_f16((1 + b%11) / 8192.f)};
        memcpy(p, scale, sizeof(scale));
        for (unsigned j = 4; j < 144; j++) p[j] = (uint8_t)(b*179 + j*71 + (b>>5));
    }
    for (int e = 0; e < NE; e++) data.router[e*E + e] = 1;
    ds4_model m = {.map = (const uint8_t *)&data, .size = sizeof(data)};
    ds4_tensor gate = {.type = DS4_TENSOR_Q4_K, .ndim = 3, .dim = {E,F,NE}, .bytes = bytes};
    ds4_tensor up = gate, down = gate;
    up.abs_offset = bytes;
    down.abs_offset = 2 * bytes;
    down.dim[0] = F;
    down.dim[1] = E;
    ds4_tensor router = {.type = DS4_TENSOR_F32, .ndim = 2, .dim = {E,NE},
                         .abs_offset = offsetof(fixture, router), .bytes = sizeof(data.router)};
    ds4_tensor shared = {.type = DS4_TENSOR_F32, .ndim = 2, .dim = {E,F},
                         .abs_offset = offsetof(fixture, shared), .bytes = sizeof(data.shared)};
    ds4_tensor sd = shared, sg = shared;
    sd.dim[0] = F;
    sd.dim[1] = E;
    sg.dim[1] = 1;
    ds4_layer_weights layer = {.ffn_gate_exps = &gate, .ffn_up_exps = &up, .ffn_down_exps = &down,
                               .ffn_gate_inp = &router, .ffn_gate_shexp = &shared, .ffn_up_shexp = &shared,
                               .ffn_down_shexp = &sd, .ffn_gate_inp_shexp = &sg};
    float x[NT * E] = {[0] = 2, [3] = 3, [E] = 2, [E+1] = 1, [2*E] = 3, [2*E+3] = 1};
    for (int i = 0; i < NT * E; i++) if (i % E >= NE) x[i] = (i*37%131 - 65) / 127.f;
    const char *limit = getenv("DS4_OPENGL_CACHE_MIB");
    const bool resident = !limit || strtoul(limit, NULL, 10) != 0;
    for (int nt = NT; nt > 0; nt -= 2) {
        float cpu[NT*E] = {0}, gpu[NT*E] = {0};
        const uint64_t before = ds4_opengl_dispatches(gl);
        m.opengl = NULL;
        qwen4_ref_moe(&m, &layer, x, cpu, nt);
        m.opengl = gl;
        qwen4_ref_moe(&m, &layer, x, gpu, nt);
        const uint64_t expected = resident ? (nt == NT ? 7 : 5) : 0;
        if (ds4_opengl_dispatches(gl) - before != expected) ds4_die("unexpected Q4_K expert dispatch count");
        check_projection("Qwen4 Q4_K experts", cpu, gpu, NT*E);
    }
    g_ds4_shape = saved;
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
    check_shape(arg, 4096, 5);
    check_shape(arg, max_width, 5);
    check_shape(arg, 257 * 32, 2);
    return NULL;
}

#include "test_opengl_state.inc"

int main(void) {
    fill_weights(projections, sizeof(projections));
    ds4_opengl *gl = ds4_opengl_open();
    if (!gl) return 1;
    check_qwen4_moe(gl);
    /* Three 34-byte blocks per row, odd row count, partial last block. */
    check_shape(gl, 95, 5);
    /* Cross a 64-block boundary and the 16-token dispatch limit. */
    check_shape(gl, 63 * 32, 2);
    check_shape(gl, 64 * 32, 17);
    check_shape(gl, 65 * 32, 3);
    check_shape(gl, 256, 4);
    pthread_t worker;
    if (pthread_create(&worker, NULL, check_worker, gl) || pthread_join(worker, NULL))
        ds4_die("OpenGL worker test failed");
    check_qwen4_bf16(gl);
    check_qwen4_state(gl);
    check_shape(gl, 32, 1);
    check_session(gl);
    printf("OpenGL Q8_0 and BF16 parity passed (%" PRIu64 " dispatches)\n", ds4_opengl_dispatches(gl));
    ds4_opengl_close(gl);
    ds4_threads_shutdown();
    return 0;
}
