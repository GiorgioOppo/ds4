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

/* Keep a row's weight words hot across tokens. The matrix and input vectors
 * are compact, including for the final tile. Use two independent FP64 sums
 * and a two-stage reduction to avoid a serial 64-term loop on lane zero. */
static const char *bf16_source =
    "#version 430 core\n"
    "layout(local_size_x=64) in;\n"
    "layout(std430,binding=0) readonly buffer W { uint w[]; };\n"
    "layout(std430,binding=1) readonly buffer X { float x[]; };\n"
    "layout(std430,binding=3) writeonly buffer Y { float y[]; };\n"
    "layout(location=0) uniform uint width;\n"
    "shared double partial[64];\n"
    "void main() {\n"
    "    uint lane = gl_LocalInvocationID.x;\n"
    "    uint id = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;\n"
    "    uint row = id / gl_NumWorkGroups.y, token = id % gl_NumWorkGroups.y;\n"
    "    uint start = row * width, xb = token * width;\n"
    "    dvec2 sum = dvec2(0.0);\n"
    "    if ((width & 1u) == 0u) {\n"
    "        for (uint i = 2u*lane; i < width; i += 128u) {\n"
    "            uint pair = w[(start+i)/2u];\n"
    "            sum.x += double(uintBitsToFloat(pair << 16)) * double(x[xb+i]);\n"
    "            sum.y += double(uintBitsToFloat(pair & 0xffff0000u)) * double(x[xb+i+1u]);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = lane; i < width; i += 64u) {\n"
    "            uint h = start+i, word = w[h/2u];\n"
    "            uint bits = (h & 1u) == 0u ? word << 16 : word & 0xffff0000u;\n"
    "            sum.x += double(uintBitsToFloat(bits)) * double(x[xb+i]);\n"
    "        }\n"
    "    }\n"
    "    partial[lane] = sum.x + sum.y;\n"
    "    barrier();\n"
    "    if (lane < 8u) {\n"
    "        double v = partial[lane];\n"
    "        for (uint i = 8u; i < 64u; i += 8u) v += partial[lane+i];\n"
    "        partial[lane] = v;\n"
    "    }\n"
    "    barrier();\n"
    "    if (lane == 0u) {\n"
    "        double v = partial[0];\n"
    "        for (uint i = 1u; i < 8u; i++) v += partial[i];\n"
    "        y[token * gl_NumWorkGroups.x + row] = float(v);\n"
    "    }\n"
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
    uint64_t dispatches;
    GLuint q8_program, bf16_program, buffers[4];
    size_t capacity[4];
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
    glGenBuffers(4, gl->buffers);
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
static void bind_weights(ds4_opengl *gl, const uint8_t *data, size_t bytes) {
    for (size_t i = 0; i < gl->count; i++) {
        const weight_tile *t = &gl->cache[i];
        if (t->data == data && t->bytes == bytes) {
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, t->buffer);
            return;
        }
    }
    size_t padded = (bytes + 3) & ~(size_t)3;
    if (padded > gl->cache_left || gl->count == sizeof(gl->cache) / sizeof(gl->cache[0])) {
        bind_buffer(gl, 0, data, bytes);
        return;
    }
    weight_tile *t = &gl->cache[gl->count++];
    t->data = data;
    t->bytes = bytes;
    gl->cache_left -= padded;
    glGenBuffers(1, &t->buffer);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, t->buffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER, padded, padded == bytes ? data : NULL, GL_STATIC_DRAW);
    if (padded != bytes) glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, bytes, data);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, t->buffer);
}

static size_t min_size(size_t a, size_t b) {
    return a < b ? a : b;
}

/* Both kernels return token-major rows. A split matrix needs a strided
 * scatter on the host. A complete matrix or a single token is contiguous. */
static bool dispatch_tile(ds4_opengl *gl, float *out, size_t rows, size_t nr, size_t nt) {
    const size_t bytes = nt * nr * sizeof(float);
    bind_buffer(gl, 3, NULL, bytes);
    if (glGetError() != GL_NO_ERROR) return false;
    glDispatchCompute(nr, nt, 1);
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
            if (!dispatch_tile(gl, out + t * rows + r, rows, nr, nt)) return false;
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
        bind_buffer(gl, 1, x + t * width, nt * width * sizeof(float));
        for (size_t r = 0; r < rows; r += row_cap) {
            const size_t nr = min_size(rows - r, row_cap);
            bind_weights(gl, (const uint8_t *)weights + r * row_bytes, nr * row_bytes);
            if (!dispatch_tile(gl, out + t * rows + r, rows, nr, nt)) return end_projection(gl, false);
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
