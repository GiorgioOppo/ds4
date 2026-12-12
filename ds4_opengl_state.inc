/* Each lane owns one column of a GDN value head and keeps it local for
 * the whole chunk. The time loop is ordered per column. Accumulating keys
 * in ascending order avoids cross-lane reductions and follows the CPU. */
static const char *gdn_source =
    "#version 430 core\n"
    "layout(local_size_x=32) in;\n"
    "layout(std430,binding=0) buffer State { float s[]; };\n"
    "layout(std430,binding=1) readonly buffer Conv { float x[]; };\n"
    "layout(std430,binding=2) readonly buffer Controls { vec2 gb[]; };\n"
    "layout(std430,binding=3) writeonly buffer Output { float y[]; };\n"
    "layout(location=0) uniform uint hk;\n"
    "layout(location=1) uniform uint nt;\n"
    "shared float a[128 * 32];\n"
    "void main() {\n"
    "    uint lane = gl_LocalInvocationID.x, v = gl_GlobalInvocationID.x;\n"
    "    uint j = gl_WorkGroupID.y, hv = gl_NumWorkGroups.y, base = j * 128u * 128u + v;\n"
    "    for (uint i = 0u; i < 128u; i++) a[i*32u + lane] = s[base + i * 128u];\n"
    "    for (uint t = 0u; t < nt; t++) {\n"
    "        uint h = t * hv + j, offset = t * (2u * hk + hv) * 128u;\n"
    "        uint q = offset + (j % hk) * 128u, k = q + hk * 128u;\n"
    "        double kv = 0.0;\n"
    "        for (uint i = 0u; i < 128u; i++) {\n"
    "            float decayed = a[i*32u + lane] * gb[h].x;\n"
    "            a[i*32u + lane] = decayed;\n"
    "            kv += double(decayed) * double(x[k+i]);\n"
    "        }\n"
    "        float delta = (x[offset + (2u*hk+j)*128u + v] - float(kv)) * gb[h].y;\n"
    "        double acc = 0.0;\n"
    "        for (uint i = 0u; i < 128u; i++) {\n"
    "            float updated = fma(x[k+i], delta, a[i*32u + lane]);\n"
    "            a[i*32u + lane] = updated;\n"
    "            acc += double(updated) * double(x[q+i]);\n"
    "        }\n"
    "        y[h*128u + v] = float(acc);\n"
    "    }\n"
    "    for (uint i = 0u; i < 128u; i++) s[base + i * 128u] = a[i*32u + lane];\n"
    "}\n";

/* One group per (query, head), 16 scores per iteration and eight lanes per
 * score. Keep the whole causal probability row local through the value sum.
 * At 2052 visible tokens the 35B indexer first discards a block of four. */
static const char *attention_source =
    "#version 430 core\n"
    "layout(local_size_x=128) in;\n"
    "layout(std430,binding=0) readonly buffer Queries { vec4 qg[]; };\n"
    "layout(std430,binding=1) readonly buffer Keys { vec4 k[]; };\n"
    "layout(std430,binding=2) readonly buffer Values { vec2 v[]; };\n"
    "layout(std430,binding=3) writeonly buffer Output { vec2 y[]; };\n"
    "layout(location=0) uniform uint hkv;\n"
    "layout(location=1) uniform uint pos;\n"
    "shared float p[2051];\n"
    "shared double part[128];\n"
    "shared float peaks[16], mx;\n"
    "shared double norm;\n"
    "void main() {\n"
    "    uint lane = gl_LocalInvocationID.x, head = gl_WorkGroupID.x;\n"
    "    uint nh = gl_NumWorkGroups.x, kh = head / (nh / hkv);\n"
    "    uint h = gl_WorkGroupID.y * nh + head, n = pos + gl_WorkGroupID.y + 1u;\n"
    "    float peak = -3.40282346e38;\n"
    "    for (uint base = 0u; base < n; base += 16u) {\n"
    "        uint i = base + lane / 8u;\n"
    "        dvec4 acc = dvec4(0.0);\n"
    "        if (i < n) {\n"
    "            for (uint d = lane % 8u; d < 64u; d += 8u)\n"
    "                acc += dvec4(qg[h * 128u + d]) * dvec4(k[(i * hkv + kh)*64u + d]);\n"
    "        }\n"
    "        part[lane] = (acc.x + acc.y) + (acc.z + acc.w);\n"
    "        barrier();\n"
    "        if (lane % 8u == 0u && i < n) {\n"
    "            double dotqk = 0.0;\n"
    "            for (uint a = 0u; a < 8u; a++) dotqk += part[lane + a];\n"
    "            p[i] = float(dotqk) * 0.0625;\n"
    "            peak = max(peak, p[i]);\n"
    "        }\n"
    "        barrier();\n"
    "    }\n"
    "    if (lane % 8u == 0u) peaks[lane / 8u] = peak;\n"
    "    barrier();\n"
    "    if (lane == 0u) {\n"
    "        mx = peaks[0];\n"
    "        for (uint i = 1u; i < 16u; i++) mx = max(mx, peaks[i]);\n"
    "    }\n"
    "    barrier();\n"
    "    double sum = 0.0;\n"
    "    for (uint i = lane; i < n; i += 128u) { p[i] = exp(p[i] - mx); sum += p[i]; }\n"
    "    part[lane] = sum;\n"
    "    barrier();\n"
    "    if (lane == 0u) {\n"
    "        norm = 0.0;\n"
    "        for (uint i = 0u; i < 128u; i++) norm += part[i];\n"
    "    }\n"
    "    barrier();\n"
    "    dvec2 acc = dvec2(0.0);\n"
    "    for (uint i = 0u; i < n; i++) acc += double(p[i]) * dvec2(v[(i*hkv+kh)*128u+lane]);\n"
    "    y[h*128u + lane] = vec2(acc / norm);\n"
    "}\n";

static bool state_dispatch(ds4_opengl *gl, GLuint nx, GLuint ny, float *out, size_t bytes) {
    bind_buffer(gl, 3, NULL, bytes);
    if (glGetError() != GL_NO_ERROR) return false;
    glDispatchCompute(nx, ny, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, bytes, out);
    if (glGetError() != GL_NO_ERROR) return false;
    __atomic_fetch_add(&gl->dispatches, 1, __ATOMIC_RELAXED);
    return true;
}

bool ds4_opengl_gdn(ds4_opengl *gl, float *out, float *state, const float *conv,
                    const float *controls, uint32_t hk, uint32_t hv, uint32_t dim, uint32_t nt) {
    if (!gl || !gl->native_gl || !out || !state || !conv || !controls || !hk || hk > hv ||
        hv > 64 || dim != 128 || !nt || nt > DS4_OPENGL_BATCH) return false;
    const size_t bytes = hv * dim * dim * sizeof(float);
    if (!begin_projection(gl)) return false;
    if (!gl->linear_program && !build_program(&gl->linear_program, gdn_source, "GDN"))
        return end_projection(gl, false);
    /* A failed read or context release must leave the CPU fallback with the
     * previous state. Output is scratch and can be recomputed in place. */
    float *next = malloc(bytes);
    if (!next) return end_projection(gl, false);
    glUseProgram(gl->linear_program);
    glUniform1ui(0, hk);
    glUniform1ui(1, nt);
    bind_buffer(gl, 0, state, bytes);
    bind_buffer(gl, 1, conv, nt * (2*hk + hv) * dim * sizeof(float));
    bind_buffer(gl, 2, controls, nt * hv * 2 * sizeof(float));
    bool ok = state_dispatch(gl, 4, hv, out, nt * hv * dim * sizeof(float));
    if (ok) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, gl->buffers[0]);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, bytes, next);
        ok = glGetError() == GL_NO_ERROR;
    }
    ok = end_projection(gl, ok);
    if (ok) memcpy(state, next, bytes);
    free(next);
    return ok;
}

bool ds4_opengl_attention(ds4_opengl *gl, float *out, const float *qg, const float *keys,
                          const float *values, uint32_t heads, uint32_t hkv,
                          uint32_t dim, uint32_t pos, uint32_t nt) {
    if (!gl || !gl->native_gl || !out || !qg || !keys || !values || !heads || heads > 64 ||
        !hkv || hkv > 8 || heads % hkv || dim != 256 || !nt || nt > DS4_OPENGL_BATCH ||
        pos > 2051u - nt || !begin_projection(gl)) return false;
    if (!gl->attention_program && !build_program(&gl->attention_program, attention_source, "causal attention"))
        return end_projection(gl, false);
    glUseProgram(gl->attention_program);
    glUniform1ui(0, hkv);
    glUniform1ui(1, pos);
    const size_t kv_bytes = (pos + nt) * hkv * dim * sizeof(float);
    const size_t out_bytes = nt * heads * dim * sizeof(float);
    bind_buffer(gl, 0, qg, 2 * out_bytes);
    bind_buffer(gl, 1, keys, kv_bytes);
    bind_buffer(gl, 2, values, kv_bytes);
    return end_projection(gl, state_dispatch(gl, heads, nt, out, out_bytes));
}
