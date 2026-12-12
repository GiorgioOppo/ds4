/* Linux OpenGL 4.3 compute for host-scheduled DeepSeek V4 and Qwen4. */
#include "ds4_opengl.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES
#include <GL/glcorearb.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Below the 128 MiB minimum SSBO size guaranteed by OpenGL 4.3. The output
 * head alone can exceed 500 MiB. Keep uploads and readbacks bounded. */
#ifndef DS4_OPENGL_TILE_BYTES
#define DS4_OPENGL_TILE_BYTES (64u << 20)
#endif

/* One workgroup per (token, output row). Each lane handles up to four
 * Q8_0 blocks per pass, carrying the overlapping word between loads.
 * A block starts on a halfword boundary, so the scale and the following
 * signed bytes alternate alignment. Never read past the final packed word.
 * Sum in block order to follow the scalar reference even on wide rows. */
static const char *q8_source =
    "#version 430 core\n"
    "layout(local_size_x=64) in;\n"
    "layout(std430,binding=0) readonly buffer W { uint w[]; };\n"
    "layout(std430,binding=1) readonly buffer X { int x[]; };\n"
    "layout(std430,binding=2) readonly buffer S { float scale[]; };\n"
    "layout(std430,binding=3) writeonly buffer Y { float y[]; };\n"
    "layout(location=0) uniform uint blocks;\n"
    "layout(location=1) uniform uint groups;\n"
    "layout(location=2) uniform uint rank;\n"
    "layout(location=3) uniform uint row0;\n"
    "shared float partial[256];\n"
    "ivec4 bytes4(int v) {\n"
    "    return ivec4(bitfieldExtract(v, 0, 8), bitfieldExtract(v, 8, 8),\n"
    "                 bitfieldExtract(v, 16, 8), bitfieldExtract(v, 24, 8));\n"
    "}\n"
    "void main() {\n"
    "    uint row = gl_WorkGroupID.x, token = gl_WorkGroupID.y;\n"
    "    uint lane = gl_LocalInvocationID.x;\n"
    "    uint xb = (token * groups + (row0 + row) / rank) * blocks;\n"
    "    precise float sum = 0.0;\n"
    "    for (uint base = 0u; base < blocks; base += 256u) {\n"
    "        uint count = min(256u, blocks - base);\n"
    "        for (uint k = lane; k < count; k += 64u) {\n"
    "            uint b = base + k;\n"
    "            uint h = (row * blocks + b) * 17u;\n"
    "            uint p = h >> 1u;\n"
    "            uint head = w[p];\n"
    "            float d = unpackHalf2x16(head)[h & 1u];\n"
    "            ivec4 acc = ivec4(0);\n"
    "            for (uint i = 0u; i < 8u; i++) {\n"
    "                uint next = w[p + i + 1u];\n"
    "                uint q = (h & 1u) != 0u ? next : (head >> 16) | (next << 16);\n"
    "                acc += bytes4(int(q)) * bytes4(x[(xb + b) * 8u + i]);\n"
    "                head = next;\n"
    "            }\n"
    "            int dot8 = (acc.x + acc.y) + (acc.z + acc.w);\n"
    "            partial[k] = (d * scale[xb+b]) * float(dot8);\n"
    "        }\n"
    "        barrier();\n"
    "        if (lane == 0u) for (uint i = 0u; i < count; i++) sum += partial[i];\n"
    "        if (base + count < blocks) barrier();\n"
    "    }\n"
    "    if (lane == 0u) y[token * gl_NumWorkGroups.x + row] = sum;\n"
    "}\n";

/* Reuse each weight word across four consecutive tokens. Keep the two
 * independent FP64 sums and reduction order of the single-token path. */
static const char *bf16_source =
    "#version 430 core\n"
    "layout(local_size_x=64) in;\n"
    "layout(std430,binding=0) readonly buffer W { uint w[]; };\n"
    "layout(std430,binding=1) readonly buffer X { float x[]; };\n"
    "layout(std430,binding=3) writeonly buffer Y { float y[]; };\n"
    "layout(location=0) uniform uint width;\n"
    "layout(location=1) uniform uint tokens;\n"
    "shared dvec4 partial[64];\n"
    "dvec4 inputs(uvec4 offset, uint i) {\n"
    "    return dvec4(x[offset.x+i], x[offset.y+i], x[offset.z+i], x[offset.w+i]);\n"
    "}\n"
    "void main() {\n"
    "    uint lane = gl_LocalInvocationID.x;\n"
    "    uint id = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;\n"
    "    uint row = id / gl_NumWorkGroups.y, token = 4u * (id % gl_NumWorkGroups.y);\n"
    "    uint start = row * width, xb = token * width;\n"
    "    uint count = min(tokens - token, 4u);\n"
    "    uvec4 offset = xb + width * min(uvec4(0,1,2,3), count - 1u);\n"
    "    dvec4 a = dvec4(0.0), b = dvec4(0.0);\n"
    "    if ((width & 1u) != 0u) {\n"
    "        for (uint i = lane; i < width; i += 64u) {\n"
    "            uint h = start+i, word = w[h/2u];\n"
    "            uint bits = (h & 1u) == 0u ? word << 16 : word & 0xffff0000u;\n"
    "            a += double(uintBitsToFloat(bits)) * inputs(offset, i);\n"
    "        }\n"
    "    } else if (count == 1u) {\n"
    "        for (uint i = 2u*lane; i < width; i += 128u) {\n"
    "            uint pair = w[(start+i)/2u];\n"
    "            a.x += double(uintBitsToFloat(pair << 16)) * double(x[xb+i]);\n"
    "            b.x += double(uintBitsToFloat(pair & 0xffff0000u)) * double(x[xb+i+1u]);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = 2u*lane; i < width; i += 128u) {\n"
    "            uint pair = w[(start+i)/2u];\n"
    "            a += double(uintBitsToFloat(pair << 16)) * inputs(offset, i);\n"
    "            b += double(uintBitsToFloat(pair & 0xffff0000u)) * inputs(offset, i+1u);\n"
    "        }\n"
    "    }\n"
    "    partial[lane] = a + b;\n"
    "    barrier();\n"
    "    if (lane < 8u) {\n"
    "        dvec4 v = partial[lane];\n"
    "        for (uint i = 8u; i < 64u; i += 8u) v += partial[lane+i];\n"
    "        partial[lane] = v;\n"
    "    }\n"
    "    barrier();\n"
    "    if (lane == 0u) {\n"
    "        dvec4 v = partial[0];\n"
    "        for (uint i = 1u; i < 8u; i++) v += partial[i];\n"
    "        for (uint j = 0u; j < count; ++j)\n"
    "            y[(token+j) * gl_NumWorkGroups.x + row] = float(v[j]);\n"
    "    }\n"
    "}\n";

/* One group consumes a Q4_K row for a routed token, four weights per
 * lane per 144-byte block. Gate and up share the input and feed SwiGLU
 * directly. The second pass reads that activation for the down projection. */
static const char *expert_source =
    "#version 430 core\n"
    "layout(local_size_x=64) in;\n"
    "layout(std430,binding=0) readonly buffer W { uint w[]; };\n"
    "layout(std430,binding=1) readonly buffer X { vec4 x[]; };\n"
    "struct Route { uint expert; float weight; };\n"
    "layout(std430,binding=2) readonly buffer R { Route route[]; };\n"
    "layout(std430,binding=4) readonly buffer U { uint up[]; };\n"
    "layout(std430,binding=5) buffer H { float mid[]; };\n"
    "layout(std430,binding=6) writeonly buffer D { float part[]; };\n"
    "layout(std430,binding=7) readonly buffer P { uint order[]; };\n"
    "layout(location=0) uniform uint used;\n"
    "layout(location=1) uniform uint width;\n"
    "layout(location=2) uniform uint down;\n"
    "layout(location=3) uniform uint first;\n"
    "layout(location=4) uniform uint start;\n"
    "shared dvec2 partial[64];\n"
    "uint wordAt(bool u, uint i) { return u ? up[i] : w[i]; }\n"
    "vec4 decode4(bool u, uint base, uint lane) {\n"
    "    uint g = lane >> 3u, shift = (g & 3u) * 8u;\n"
    "    vec2 d = unpackHalf2x16(wordAt(u,base));\n"
    "    uint a = wordAt(u,base+1u) >> shift, b = wordAt(u,base+2u) >> shift;\n"
    "    uint c = wordAt(u,base+3u) >> shift;\n"
    "    uint sc = g < 4u ? a & 63u : (c & 15u) | ((a & 192u) >> 2u);\n"
    "    uint mn = g < 4u ? b & 63u : ((c >> 4u) & 15u) | ((b & 192u) >> 2u);\n"
    "    uint q = wordAt(u,base + 4u + (g >> 1u)*8u + (lane & 7u)) >> ((g & 1u)*4u);\n"
    "    vec4 values = vec4((uvec4(q) >> uvec4(0,8,16,24)) & 15u);\n"
    "    return (d.x * float(sc)) * values - d.y * float(mn);\n"
    "}\n"
    "void main() {\n"
    "    uint lane = gl_LocalInvocationID.x, rows = gl_NumWorkGroups.x;\n"
    "    uint pair = order[start+gl_WorkGroupID.y], row = gl_WorkGroupID.x;\n"
    "    uint r = (route[pair].expert - first)*rows + row;\n"
    "    uint xb = (down == 0u ? pair / used : pair) * width;\n"
    "    dvec2 sum = dvec2(0.0);\n"
    "    for (uint b = 0u; b < width/256u; ++b) {\n"
    "        uint p = (r*(width/256u)+b)*36u;\n"
    "        uint i = xb + b*256u + 4u*lane;\n"
    "        vec4 v = down == 0u ? x[i/4u] : vec4(mid[i],mid[i+1u],mid[i+2u],mid[i+3u]);\n"
    "        sum.x += dot(dvec4(decode4(false,p,lane)),dvec4(v));\n"
    "        if (down == 0u) sum.y += dot(dvec4(decode4(true,p,lane)),dvec4(v));\n"
    "    }\n"
    "    partial[lane] = sum;\n"
    "    barrier();\n"
    "    if (lane < 8u) {\n"
    "        dvec2 v = partial[lane];\n"
    "        for (uint i = 8u; i < 64u; i += 8u) v += partial[lane+i];\n"
    "        partial[lane] = v;\n"
    "    }\n"
    "    barrier();\n"
    "    if (lane == 0u) {\n"
    "        dvec2 v = partial[0];\n"
    "        for (uint i = 1u; i < 8u; ++i) v += partial[i];\n"
    "        if (down == 0u) {\n"
    "            float a = float(v.x), e = exp(-abs(a));\n"
    "            float sigmoid = (a >= 0.0 ? 1.0 : e) / (1.0 + e);\n"
    "            mid[pair*rows+row] = (a * sigmoid) * float(v.y);\n"
    "        } else part[pair*rows+row] = float(v.x);\n"
    "    }\n"
    "}\n";

/* After all expert tiles have run, restore the original top-k summation order. */
static const char *reduce_source =
    "#version 430 core\n"
    "layout(local_size_x=64) in;\n"
    "struct Route { uint expert; float weight; };\n"
    "layout(std430,binding=2) readonly buffer R { Route route[]; };\n"
    "layout(std430,binding=3) writeonly buffer Y { float y[]; };\n"
    "layout(std430,binding=6) readonly buffer D { float part[]; };\n"
    "layout(location=0) uniform uint used;\n"
    "void main() {\n"
    "    uint i = gl_GlobalInvocationID.x, t = gl_WorkGroupID.y;\n"
    "    uint width = gl_NumWorkGroups.x * 64u;\n"
    "    precise float sum = 0.0;\n"
    "    for (uint k = t*used; k < (t+1u)*used; ++k)\n"
    "        sum += route[k].weight * part[k*width+i];\n"
    "    y[t*width+i] = sum;\n"
    "}\n";

typedef struct {
    const uint8_t *data;
    size_t bytes;
    GLuint buffer;
} weight_tile;

struct ds4_opengl {
    EGLDisplay display;
    EGLContext context;
    EGLSurface surface;
    pthread_mutex_t lock;
    bool failed, bf16_logged;
    GLuint linear_program, attention_program;
    uint64_t dispatches;
    GLuint q8_program, bf16_program, buffers[8];
    GLuint expert_program, reduce_program;
    bool native_gl, experts_logged;
    size_t capacity[8];
    size_t cache_left, count;
    weight_tile cache[1024];
};

static bool create_context(ds4_opengl *gl, EGLDisplay display) {
    if (display == EGL_NO_DISPLAY || !eglInitialize(display, NULL, NULL)) return false;
    const EGLint config_attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE
    };
    const EGLint ctx_attrs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 3,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE
    };
    const EGLint surface_attrs[] = { EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE };
    EGLConfig config;
    EGLint n;
    EGLContext context = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    if (eglChooseConfig(display, config_attrs, &config, 1, &n) && n > 0) {
        context = eglCreateContext(display, config, EGL_NO_CONTEXT, ctx_attrs);
        if (context != EGL_NO_CONTEXT)
            surface = eglCreatePbufferSurface(display, config, surface_attrs);
        if (surface != EGL_NO_SURFACE && eglMakeCurrent(display, surface, surface, context)) {
            gl->display = display;
            gl->context = context;
            gl->surface = surface;
            return true;
        }
    }
    if (surface != EGL_NO_SURFACE) eglDestroySurface(display, surface);
    if (context != EGL_NO_CONTEXT) eglDestroyContext(display, context);
    eglTerminate(display);
    return false;
}

static bool open_display(ds4_opengl *gl) {
    if (!eglBindAPI(EGL_OPENGL_API)) return false;
    if (create_context(gl, eglGetDisplay(EGL_DEFAULT_DISPLAY))) return true;

    /* With no window server use an EGL device (including proprietary
     * drivers), then try Mesa's surfaceless platform. */
    PFNEGLQUERYDEVICESEXTPROC query =
        (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
    PFNEGLGETPLATFORMDISPLAYEXTPROC platform =
        (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
    EGLDeviceEXT devices[16];
    EGLint count;
    if (platform && query && query(16, devices, &count)) {
        for (int i = 0; i < count; i++) {
            if (create_context(gl, platform(EGL_PLATFORM_DEVICE_EXT, devices[i], NULL))) return true;
        }
    }
    return platform && create_context(gl, platform(EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL));
}

static bool build_program(GLuint *program, const char *source, const char *name) {
    char log[2048] = {0};
    GLint ok = 0;
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader, 1, &source, NULL);
    glCompileShader(shader);
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        glGetShaderInfoLog(shader, sizeof(log), NULL, log);
        fprintf(stderr, "ds4: OpenGL %s shader compilation failed: %s\n", name, log);
        glDeleteShader(shader);
        return false;
    }
    *program = glCreateProgram();
    glAttachShader(*program, shader);
    glDeleteShader(shader);
    glLinkProgram(*program);
    glGetProgramiv(*program, GL_LINK_STATUS, &ok);
    if (!ok) {
        glGetProgramInfoLog(*program, sizeof(log), NULL, log);
        fprintf(stderr, "ds4: OpenGL %s shader link failed: %s\n", name, log);
        return false;
    }
    return glGetError() == GL_NO_ERROR;
}

ds4_opengl *ds4_opengl_open(void) {
    size_t mib = 512;
    const char *env = getenv("DS4_OPENGL_CACHE_MIB");
    if (env) {
        char *end;
        errno = 0;
        mib = strtoul(env, &end, 10);
        if (errno || end == env || *end || mib > SIZE_MAX >> 20) {
            fprintf(stderr, "ds4: invalid DS4_OPENGL_CACHE_MIB\n");
            return NULL;
        }
    }
    ds4_opengl *gl = calloc(1, sizeof(*gl));
    if (!gl || pthread_mutex_init(&gl->lock, NULL)) {
        free(gl);
        return NULL;
    }
    gl->cache_left = mib << 20;
    if (!open_display(gl)) {
        fprintf(stderr, "ds4: cannot create an EGL OpenGL 4.3 core context; check drivers or use --cpu\n");
        ds4_opengl_close(gl);
        return NULL;
    }
    fprintf(stderr, "ds4: OpenGL %s, %s (Q8_0 and BF16 projections, %zu MiB cache limit)\n",
            glGetString(GL_VERSION), glGetString(GL_RENDERER), mib);
    /* The projection-only adapter accepts just Q8_0 and BF16 shaders. */
    gl->native_gl = !getenv("DS4_METAL_SOCKET");
    glGenBuffers(8, gl->buffers);
    if (!build_program(&gl->q8_program, q8_source, "Q8_0") ||
        !build_program(&gl->bf16_program, bf16_source, "BF16") ||
        !eglMakeCurrent(gl->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)) {
        ds4_opengl_close(gl);
        return NULL;
    }
    return gl;
}

void ds4_opengl_close(ds4_opengl *gl) {
    if (!gl) return;
    if (gl->context != EGL_NO_CONTEXT) {
        /* No shared contexts. Destroying this one releases all GL objects,
         * including partially initialized programs and cached weights. */
        if (eglGetCurrentContext() == gl->context)
            eglMakeCurrent(gl->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroySurface(gl->display, gl->surface);
        eglDestroyContext(gl->display, gl->context);
        eglTerminate(gl->display);
    }
    pthread_mutex_destroy(&gl->lock);
    free(gl);
}

uint64_t ds4_opengl_dispatches(const ds4_opengl *gl) {
    return __atomic_load_n(&gl->dispatches, __ATOMIC_RELAXED);
}

static void bind_buffer(ds4_opengl *gl, unsigned binding, const void *data, size_t bytes) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, gl->buffers[binding]);
    if (gl->capacity[binding] < bytes) {
        gl->capacity[binding] = (bytes + 3) & ~(size_t)3;
        glBufferData(GL_SHADER_STORAGE_BUFFER, gl->capacity[binding], NULL, GL_DYNAMIC_COPY);
    }
    if (data) glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, bytes, data);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, gl->buffers[binding]);
}

/* Pin the first immutable tiles up to the budget. Streaming the remainder
 * avoids evicting the entire cache on every pass through the layers. */
static GLuint cached_weights(ds4_opengl *gl, const uint8_t *data, size_t bytes) {
    for (size_t i = 0; i < gl->count; i++) {
        const weight_tile *t = &gl->cache[i];
        if (t->data == data && t->bytes == bytes) return t->buffer;
    }
    return 0;
}

static GLuint pin_weights(ds4_opengl *gl, const uint8_t *data, size_t bytes) {
    GLuint buffer = cached_weights(gl, data, bytes);
    if (buffer) return buffer;
    size_t padded = (bytes + 3) & ~(size_t)3;
    if (padded > gl->cache_left || gl->count == sizeof(gl->cache) / sizeof(gl->cache[0])) return 0;
    weight_tile *t = &gl->cache[gl->count++];
    t->data = data;
    t->bytes = bytes;
    gl->cache_left -= padded;
    glGenBuffers(1, &t->buffer);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, t->buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER, padded, padded == bytes ? data : NULL, GL_STATIC_DRAW);
    if (padded != bytes) glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, bytes, data);
    return t->buffer;
}

static void bind_weights(ds4_opengl *gl, const uint8_t *data, size_t bytes) {
    GLuint buffer = pin_weights(gl, data, bytes);
    if (buffer) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);
    else bind_buffer(gl, 0, data, bytes);
}

static size_t min_size(size_t a, size_t b) {
    return a < b ? a : b;
}

/* Both kernels return token-major rows. A split matrix needs a strided
 * scatter on the host. A complete matrix or a single token is contiguous. */
static bool dispatch_tile(ds4_opengl *gl, float *out, size_t rows, size_t nr, size_t nt, size_t groups_y) {
    const size_t bytes = nt * nr * sizeof(float);
    bind_buffer(gl, 3, NULL, bytes);
    if (glGetError() != GL_NO_ERROR) return false;
    glDispatchCompute(nr, groups_y, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    if (nt == 1 || nr == rows) {
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, bytes, out);
    } else {
        const float *y = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, bytes, GL_MAP_READ_BIT);
        if (!y) return false;
        for (size_t i = 0; i < nt; i++)
            memcpy(out + i * rows, y + i * nr, nr * sizeof(float));
        if (!glUnmapBuffer(GL_SHADER_STORAGE_BUFFER)) return false;
    }
    if (glGetError() != GL_NO_ERROR) return false;
    __atomic_fetch_add(&gl->dispatches, 1, __ATOMIC_RELAXED);
    return true;
}

static bool project_q8(ds4_opengl *gl, float *out, const uint8_t *weights,
                    const int8_t *xq, const float *scales, size_t blocks,
                    size_t groups, size_t rank, size_t tokens) {
    const size_t rows = groups * rank, stride = blocks * groups;
    const size_t row_bytes = blocks * 34;
    /* 65535 workgroups per axis are guaranteed. Form a compact output tile
     * and scatter it back into the token-major destination after readback. */
    const size_t row_cap = min_size(65535, DS4_OPENGL_TILE_BYTES / row_bytes);
    /* Each token scans the weight tile. Bound work per dispatch as well as
     * storage, even when a long prefill has very small input/output rows. */
    const size_t input_cap = min_size(16, DS4_OPENGL_TILE_BYTES / (stride * 32));
    glUseProgram(gl->q8_program);
    glUniform1ui(0, blocks);
    glUniform1ui(1, groups);
    glUniform1ui(2, rank);
    for (size_t r = 0; r < rows; r += row_cap) {
        const size_t nr = min_size(rows - r, row_cap);
        const size_t token_cap = min_size(input_cap, DS4_OPENGL_TILE_BYTES / (nr * sizeof(float)));
        bind_weights(gl, weights + r * row_bytes, nr * row_bytes);
        glUniform1ui(3, r);
        for (size_t t = 0; t < tokens; t += token_cap) {
            const size_t nt = min_size(tokens - t, token_cap);
            bind_buffer(gl, 1, xq + t * stride * 32, nt * stride * 32);
            bind_buffer(gl, 2, scales + t * stride, nt * stride * sizeof(float));
            if (!dispatch_tile(gl, out + t * rows + r, rows, nr, nt, nt)) return false;
        }
    }
    return true;
}

/* The server can open a model on one thread and run it on another.
 * Release the context before handing it over to the next caller. */
static bool begin_projection(ds4_opengl *gl) {
    pthread_mutex_lock(&gl->lock);
    if (!gl->failed) {
        if (eglBindAPI(EGL_OPENGL_API) &&
            eglMakeCurrent(gl->display, gl->surface, gl->surface, gl->context)) return true;
        fprintf(stderr, "ds4: cannot bind OpenGL context; disabling offload\n");
        gl->failed = true;
    }
    pthread_mutex_unlock(&gl->lock);
    return false;
}

static bool end_projection(ds4_opengl *gl, bool ok) {
    if (!eglMakeCurrent(gl->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)) ok = false;
    if (!ok) {
        fprintf(stderr, "ds4: OpenGL dispatch failed; recomputing on CPU and disabling offload\n");
        gl->failed = true;
    }
    pthread_mutex_unlock(&gl->lock);
    return ok;
}

bool ds4_opengl_q8_0(ds4_opengl *gl, float *out, const uint8_t *weights,
                     const int8_t *xq, const float *scales, uint64_t blocks,
                     uint64_t groups, uint64_t rank, uint64_t tokens) {
    if (!gl || !out || !weights || !xq || !scales || !groups || !rank || !blocks || !tokens ||
        blocks > DS4_OPENGL_TILE_BYTES / 34 || groups > DS4_OPENGL_TILE_BYTES / 32 / blocks ||
        rank > UINT32_MAX / groups || tokens > SIZE_MAX / (groups * rank) / sizeof(float) ||
        tokens > SIZE_MAX / (groups * blocks) / 32 || groups * rank > SIZE_MAX / (blocks * 34))
        return false;
    if (!begin_projection(gl)) return false;
    return end_projection(gl, project_q8(gl, out, weights, xq, scales, blocks, groups, rank, tokens));
}

bool ds4_opengl_bf16_batch(ds4_opengl *gl, float *out, const uint16_t *weights,
                           const float *x, uint64_t width, uint64_t rows, uint64_t tokens) {
    if (!gl || !out || !weights || !x || !width || !rows || !tokens ||
        width > DS4_OPENGL_TILE_BYTES / sizeof(float) || rows > SIZE_MAX / width / sizeof(*weights) ||
        tokens > SIZE_MAX / sizeof(float) / rows || tokens > SIZE_MAX / sizeof(float) / width)
        return false;
    if (!begin_projection(gl)) return false;
    const size_t row_bytes = width * sizeof(*weights);
    const size_t floats = DS4_OPENGL_TILE_BYTES / sizeof(float);
    const size_t row_cap = min_size(65535, min_size(DS4_OPENGL_TILE_BYTES / row_bytes, floats));
    const size_t tile_rows = min_size(rows, row_cap);
    const size_t token_cap = min_size(DS4_OPENGL_BATCH, min_size(floats / width, floats / tile_rows));
    glUseProgram(gl->bf16_program);
    glUniform1ui(0, width);
    for (size_t t = 0; t < tokens; t += token_cap) {
        const size_t nt = min_size(tokens - t, token_cap);
        glUniform1ui(1, nt);
        bind_buffer(gl, 1, x + t * width, nt * width * sizeof(float));
        for (size_t r = 0; r < rows; r += row_cap) {
            const size_t nr = min_size(rows - r, row_cap);
            bind_weights(gl, (const uint8_t *)weights + r * row_bytes, nr * row_bytes);
            if (!dispatch_tile(gl, out + t * rows + r, rows, nr, nt, (nt + 3) / 4)) return end_projection(gl, false);
        }
    }
    if (!gl->bf16_logged) {
        fprintf(stderr, "ds4: OpenGL BF16 projection completed (%zu rows, %zu columns, %zu tokens)\n",
                (size_t)rows, (size_t)width, (size_t)tokens);
        gl->bf16_logged = true;
    }
    return end_projection(gl, true);
}

bool ds4_opengl_bf16(ds4_opengl *gl, float *out, const uint16_t *weights,
                     const float *x, uint64_t width, uint64_t rows) {
    return ds4_opengl_bf16_batch(gl, out, weights, x, width, rows, 1);
}

bool ds4_opengl_q4_moe(ds4_opengl *gl, float *out, const float *x,
                       const uint8_t *gate, const uint8_t *up, const uint8_t *down,
                       const ds4_opengl_route *routes, uint32_t tokens, uint32_t used,
                       uint32_t experts, uint32_t width, uint32_t hidden) {
    enum { max_experts = 512, max_used = 16, max_bytes = 64 << 20 };
    _Static_assert(sizeof(ds4_opengl_route) == 8, "Q4_K std430 route layout");
    if (!gl || !gl->native_gl || !out || !x || !gate || !up || !down || !routes ||
        !tokens || tokens > DS4_OPENGL_BATCH || !used || used > max_used ||
        used > experts || experts > max_experts ||
        !width || width % 256 || !hidden || hidden % 256 ||
        width > 65535 || hidden > 65535) return false;
    const uint32_t pairs = tokens * used;
    const size_t stride = (size_t)width / 256 * hidden * 144;
    if (stride > max_bytes || experts > SIZE_MAX / 3 / stride ||
        width > max_bytes / sizeof(float) / pairs || hidden > max_bytes / sizeof(float) / pairs)
        return false;

    /* Count-sort by expert for weight locality. Each tile covers whole
     * experts, so all three matrices use the same subrange of this list. */
    uint32_t offsets[max_experts + 1] = {0}, order[DS4_OPENGL_BATCH * max_used];
    for (uint32_t i = 0; i < pairs; i++) {
        if (routes[i].expert >= experts) return false;
        offsets[routes[i].expert]++;
    }
    for (uint32_t e = 1; e <= experts; e++) offsets[e] += offsets[e-1];
    for (uint32_t i = pairs; i > 0; i--) order[--offsets[routes[i-1].expert]] = i-1;

    /* A 35B layer has three 144 MiB matrices. Cache the whole layer or
     * leave it on the CPU, never stream it again for every generated token. */
    uint32_t cap = min_size(DS4_OPENGL_TILE_BYTES, max_bytes) / stride;
    if (cap == 0) cap = 1;
    const uint32_t tiles = (experts + cap - 1) / cap;
    if (!begin_projection(gl)) return false;
    if ((3 * stride * experts > gl->cache_left ||
         3 * tiles > sizeof(gl->cache) / sizeof(gl->cache[0]) - gl->count) &&
        !cached_weights(gl, gate, min_size(experts, cap) * stride)) {
        end_projection(gl, true);
        return false;
    }
    if (!gl->expert_program &&
        (!build_program(&gl->expert_program, expert_source, "Q4_K experts") ||
         !build_program(&gl->reduce_program, reduce_source, "Q4_K reduction")))
        return end_projection(gl, false);

    const size_t bytes = (size_t)tokens * width * sizeof(float);
    bind_buffer(gl, 1, x, bytes);
    bind_buffer(gl, 2, routes, pairs * sizeof(*routes));
    bind_buffer(gl, 5, NULL, (size_t)pairs * hidden * sizeof(float));
    bind_buffer(gl, 6, NULL, (size_t)pairs * width * sizeof(float));
    bind_buffer(gl, 7, order, pairs * sizeof(*order));
    glUseProgram(gl->expert_program);
    glUniform1ui(0, used);
    unsigned dispatches = 0;
    for (uint32_t pass = 0; pass < 2; pass++) {
        glUniform1ui(1, pass ? hidden : width);
        glUniform1ui(2, pass);
        for (uint32_t e = 0; e < experts; e += cap) {
            const uint32_t n = min_size(cap, experts - e);
            const GLuint matrix = pin_weights(gl, (pass ? down : gate) + e * stride, n * stride);
            if (!matrix) return end_projection(gl, false);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, matrix);
            if (!pass) {
                const GLuint u = pin_weights(gl, up + e * stride, n * stride);
                if (!u) return end_projection(gl, false);
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, u);
            }
            if (glGetError() != GL_NO_ERROR) return end_projection(gl, false);
            const uint32_t count = offsets[e+n] - offsets[e];
            if (!count) continue;
            glUniform1ui(3, e);
            glUniform1ui(4, offsets[e]);
            glDispatchCompute(pass ? width : hidden, count, 1);
            dispatches++;
        }
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
    glUseProgram(gl->reduce_program);
    glUniform1ui(0, used);
    bind_buffer(gl, 3, NULL, bytes);
    if (glGetError() != GL_NO_ERROR) return end_projection(gl, false);
    glDispatchCompute(width / 64, tokens, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, bytes, out);
    if (glGetError() != GL_NO_ERROR) return end_projection(gl, false);
    __atomic_fetch_add(&gl->dispatches, dispatches + 1, __ATOMIC_RELAXED);
    if (!gl->experts_logged) {
        fprintf(stderr, "ds4: OpenGL Q4_K routed experts completed (%u of %u, %u tokens)\n",
                used, experts, tokens);
        gl->experts_logged = true;
    }
    return end_projection(gl, true);
}

#include "ds4_opengl_state.inc"
