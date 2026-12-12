/* Compare against DS4's CPU loops, including a chunk split, nonzero
 * recurrent state, grouped heads, and a dense-to-sparse boundary. */
static void check_qwen4_state(ds4_opengl *gl) {
    if (getenv("DS4_METAL_SOCKET")) return; // Projection-only adapter.
    const ds4_shape saved = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_QWEN4_35B;
    const uint64_t before = ds4_opengl_dispatches(gl);
    {
        enum { hk = 2, hv = 4, d = 128, nt = 5, n = nt * hv, conv_dim = (2 * hk + hv) * d };
        g_ds4_shape.n_lin_k_head = hk;
        g_ds4_shape.n_lin_v_head = hv;
        float a[n], b[n], A[hv], dt[hv], norm[d], z[n * d], conv[nt * conv_dim], gb[2 * n];
        float cpu[n * d], gpu[n * d];
        static float cpu_state[hv * d * d], gpu_state[hv * d * d];
        for (int i = 0; i < hv * d * d; i++) cpu_state[i] = gpu_state[i] = (i % 93 - 45) * .001f;
        for (int i = 0; i < n; i++) { a[i] = .15f * (i % 7 - 3); b[i] = .2f * (i - 7); }
        for (int i = 0; i < hv; i++) { A[i] = -.1f * (i + 1); dt[i] = .01f * i; }
        for (int i = 0; i < d; i++) norm[i] = .75f + .03f * (i % 17);
        for (int i = 0; i < n * d; i++) z[i] = (i % 71 - 35) * .1f;
        for (int i = 0; i < nt * conv_dim; i++) conv[i] = ((i * 13) % 97 - 48) * .003f;
        qwen4_ref_linear_ctx c = {.conv = conv, .z = z, .a = a, .b = b, .A = A, .dt = dt,
                                  .nw = norm, .state = cpu_state, .o = cpu, .nt = nt};
        qwen4_ref_linear_heads(&c, 0, hv);
        c.state = gpu_state;
        c.o = gpu;
        c.nt = nt - 1;
        if (!qwen4_opengl_linear_heads(gl, &c, gb)) ds4_die("GDN prefill failed");
        c.conv += c.nt * conv_dim;
        c.a += c.nt * hv;
        c.b += c.nt * hv;
        c.z += c.nt * hv * d;
        c.o += c.nt * hv * d;
        c.nt = 1;
        if (!qwen4_opengl_linear_heads(gl, &c, gb)) ds4_die("GDN extension failed");
        check_projection("GDN outputs", cpu, gpu, n * d);
        check_projection("GDN state", cpu_state, gpu_state, hv * d * d);
    }
    {
        enum { h = 4, hkv = 2, d = 256, pos = 14, nt = 6, cap = pos + nt, width = h * d };
        g_ds4_shape.n_head = h;
        g_ds4_shape.n_head_kv = hkv;
        g_ds4_shape.n_indexer_top_k = 16;
        float keys[cap * hkv * d], values[cap * hkv * d], qg[nt * 2 * width];
        float cpu[nt * width] = {0}, gpu[nt * width] = {0}, p[cap];
        int32_t sel[cap];
        for (int i = 0; i < cap * hkv * d; i++) {
            keys[i] = ((i * 17) % 89 - 44) / 29.0f;
            values[i] = ((i * 7) % 53 - 26) / 11.0f;
        }
        for (int i = 0; i < nt * 2 * width; i++) qg[i] = ((i * 23) % 67 - 33) / 9.0f;
        qwen4_ref_state st = {.attn_k = keys, .attn_v = values, .cap = cap};
        for (int t = 0; t < nt - 1; t++)
            qwen4_ref_attention_step(NULL, NULL, 0, &st, pos + t, qg + t * 2 * width,
                                      NULL, sel, p, cpu + t * width);
        if (qwen4_opengl_dense_attention(gl, &st, 0, pos, nt, qg, gpu) != nt - 1)
            ds4_die("incorrect QSA boundary");
        check_projection("causal attention", cpu, gpu, nt * width);
    }
    if (ds4_opengl_dispatches(gl) != before + 3) ds4_die("Qwen4 state dispatch count");
    g_ds4_shape = saved;
    puts("Qwen4 OpenGL GDN and causal attention parity passed");
}
