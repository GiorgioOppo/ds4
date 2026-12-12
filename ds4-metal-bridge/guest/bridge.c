/*
 * Linux LD_PRELOAD adapter for DwarfStar OpenGL. Mesa owns the EGL
 * contexts, shader compiler, program objects and SSBOs. Only these two
 * application-specific dispatches are replaced by synchronous Metal RPCs.
 * This is deliberately not a generic OpenGL implementation.
 */
#define _GNU_SOURCE
#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <GL/glcorearb.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#include "shader-allowlist.h"

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error The DS4 Metal protocol requires a little-endian guest
#endif

enum { MAGIC = 0x314d5344, Q8 = 1, BF16 = 2, MAX_TILE = 64 << 20 };
enum { SSBO = GL_SHADER_STORAGE_BUFFER };
_Static_assert(sizeof(GLuint) == 4 && sizeof(GLfloat) == 4, "Expected 32-bit GL types");

typedef struct {
    GLuint id;
    uint32_t bytes;
} CachedTile;

/* DS4 serializes access, but moves its context between worker threads. */
typedef struct Session {
    EGLContext context;
    int fd;
    void *scratch;
    size_t capacity, tile_count, cached_bytes, cache_limit;
    CachedTile tiles[1024];  /* Same upper bound as ds4_opengl.c. */
    unsigned long long q8, bf16, hits;
    struct Session *next;
} Session;

static Session *sessions;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

/* No silent CPU fallback and no partially filled output on a broken stream. */
static _Noreturn void fail(const char *msg) {
    fprintf(stderr, "ds4-metal: %s\n", msg);
    _Exit(EXIT_FAILURE);
}

static _Noreturn void io_fail(const char *op) {
    fprintf(stderr, "ds4-metal: %s: %s\n", op, strerror(errno));
    _Exit(EXIT_FAILURE);
}

static void check_gl(const char *where) {
    GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        fprintf(stderr, "ds4-metal: GL error 0x%x during %s\n", error, where);
        _Exit(EXIT_FAILURE);
    }
}

static Session *session(EGLContext ctx) {
    for (Session *s = sessions; s; s = s->next)
        if (s->context == ctx) return s;

    const char *path = getenv("DS4_METAL_SOCKET");
    if (!path) path = "/run/ds4-metal.sock";
    struct sockaddr_un addr = {.sun_family = AF_UNIX};
    if (path[0] != '/' || strlen(path) >= sizeof(addr.sun_path))
        fail("DS4_METAL_SOCKET must be an absolute Unix socket path that fits sun_path");
    strcpy(addr.sun_path, path);
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) io_fail("socket");
    const struct timeval timeout = {.tv_sec = 60};
    if (setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)))
        io_fail("setsockopt");
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr))) io_fail(path);

    Session *s = calloc(1, sizeof(*s));
    if (!s) fail("cannot allocate session");
    /* A tile fits in uint32_t, but all the Qwen projections exceed 4 GiB. */
    const char *budget = getenv("DS4_METAL_CACHE_MIB");
    char *end = NULL;
    unsigned long mib = budget ? strtoul(budget, &end, 10) : 1024;
    if ((budget && (end == budget || *end)) || mib > 65536)
        fail("invalid DS4_METAL_CACHE_MIB");
    s->cache_limit = (size_t)mib << 20;
    s->fd = fd;
    s->context = ctx;
    s->next = sessions;
    sessions = s;
    fprintf(stderr, "ds4-metal: routing DS4 dispatches to %s, EGL and buffers remain in the guest\n", path);
    return s;
}

EGLBoolean EGLAPIENTRY eglDestroyContext(EGLDisplay dpy, EGLContext ctx) {
    PFNEGLDESTROYCONTEXTPROC destroy = (PFNEGLDESTROYCONTEXTPROC)dlsym(RTLD_NEXT, "eglDestroyContext");
    if (!destroy) fail("cannot resolve Mesa eglDestroyContext");
    pthread_mutex_lock(&lock);
    EGLBoolean ok = destroy(dpy, ctx);
    if (ok) {
        for (Session **slot = &sessions; *slot; slot = &(*slot)->next) {
            Session *s = *slot;
            if (s->context != ctx) continue;
            *slot = s->next;
            fprintf(stderr, "ds4-metal: completed Q8_0=%llu BF16=%llu cache_hits=%llu\n",
                    s->q8, s->bf16, s->hits);
            close(s->fd);
            free(s->scratch);
            free(s);
            break;
        }
    }
    pthread_mutex_unlock(&lock);
    return ok;
}

static void send_all(int fd, const void *data, size_t count) {
    const unsigned char *p = data;
    while (count) {
        ssize_t n = send(fd, p, count, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) io_fail("send");
        if (!n) fail("short send");
        p += n;
        count -= (size_t)n;
    }
}

static void recv_all(int fd, void *data, size_t count) {
    unsigned char *p = data;
    while (count) {
        ssize_t n = recv(fd, p, count, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) io_fail("recv");
        if (!n) fail("host disconnected during a reply");
        p += n;
        count -= (size_t)n;
    }
}

/* DS4 calls glDeleteShader after attachment. The shader object and source
 * remain available for introspection until the linked program is deleted. */
static GLuint shader_kind(GLuint program) {
    GLint linked = 0, compiled = 0, type = 0, length = 0;
    GLuint shader[2] = {0};
    GLsizei count = 0, copied = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    glGetAttachedShaders(program, 2, &count, shader);
    if (!linked || count != 1) fail("expected one linked DS4 compute shader");
    glGetShaderiv(shader[0], GL_COMPILE_STATUS, &compiled);
    glGetShaderiv(shader[0], GL_SHADER_TYPE, &type);
    glGetShaderiv(shader[0], GL_SHADER_SOURCE_LENGTH, &length);
    if (!compiled || type != GL_COMPUTE_SHADER ||
        (length != (GLint)sizeof(q8_source) && length != (GLint)sizeof(bf16_source)))
        fail("unsupported compute shader");
    char source[sizeof(q8_source) > sizeof(bf16_source) ? sizeof(q8_source) : sizeof(bf16_source)];
    glGetShaderSource(shader[0], sizeof(source), &copied, source);
    check_gl("shader identification");
    if (copied != length - 1) fail("incomplete shader source");
    if (length == (GLint)sizeof(q8_source) && !memcmp(source, q8_source, sizeof(q8_source))) return Q8;
    if (length == (GLint)sizeof(bf16_source) && !memcmp(source, bf16_source, sizeof(bf16_source))) return BF16;
    fail("shader source is not on the DS4 allowlist");
}

static void *scratch(Session *s, uint32_t n) {
    if (n > s->capacity) {
        s->scratch = realloc(s->scratch, n);
        if (!s->scratch) fail("cannot allocate transfer buffer");
        s->capacity = n;
    }
    return s->scratch;
}

static GLuint binding(GLuint index, uint64_t n, GLint *usage) {
    GLint name = 0, capacity = 0;
    if (!n || n > MAX_TILE) fail("invalid tile size");
    glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, index, &name);
    if (!name) fail("missing DS4 storage buffer");
    glBindBuffer(SSBO, (GLuint)name);
    glGetBufferParameteriv(SSBO, GL_BUFFER_SIZE, &capacity);
    if (usage) glGetBufferParameteriv(SSBO, GL_BUFFER_USAGE, usage);
    check_gl("storage buffer validation");
    if (capacity < (GLint)n) fail("undersized DS4 storage buffer");
    return (GLuint)name;
}

static void send_buffer(Session *s, GLuint id, uint32_t bytes) {
    if (bytes == 0) return;
    void *p = scratch(s, bytes);
    glBindBuffer(SSBO, id);
    glGetBufferSubData(SSBO, 0, bytes, p);
    check_gl("reading storage buffer");
    send_all(s->fd, p, bytes);
}

static void receive_output(Session *s, GLuint id, uint32_t bytes) {
    uint32_t response[3];
    recv_all(s->fd, response, sizeof(response));
    if (response[0] != MAGIC) fail("invalid host response magic");
    if (response[1]) {
        char error[4097];
        if (response[2] >= sizeof(error)) fail("oversized host error");
        recv_all(s->fd, error, response[2]);
        error[response[2]] = 0;
        fail(error);
    }
    if (response[2] != bytes) fail("unexpected result size");
    void *out = scratch(s, bytes);
    recv_all(s->fd, out, bytes);
    glBindBuffer(SSBO, id);
    glBufferSubData(SSBO, 0, bytes, out);
    check_gl("writing result");
}

void APIENTRY glDispatchCompute(GLuint rows, GLuint groups_y, GLuint depth) {
    EGLContext ctx = eglGetCurrentContext();
    if (ctx == EGL_NO_CONTEXT) fail("dispatch without EGL context");
    if (!rows || rows > 65535 || !groups_y || groups_y > 16 || depth != 1)
        fail("unexpected workgroup dimensions");
    GLint program = 0, previous = 0;
    glGetIntegerv(GL_CURRENT_PROGRAM, &program);
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_BINDING, &previous);
    if (!program) fail("dispatch without active program");
    GLuint kind = shader_kind((GLuint)program);
    GLuint u[4] = {0};
    for (GLint i = 0; i < (kind == Q8 ? 4 : 2); ++i)
        glGetUniformuiv((GLuint)program, i, &u[i]);
    check_gl("reading uniforms");

    GLuint tokens = groups_y;
    uint64_t weights, inputs, scales = 0;
    if (kind == Q8) {
        uint64_t blocks = u[0], groups = u[1], rank = u[2], row0 = u[3];
        if (!blocks || !groups || !rank || blocks * groups > MAX_TILE / 32 ||
            rank * groups > UINT32_MAX || row0 + rows > groups * rank)
            fail("invalid Q8 uniforms");
        weights = 34 * blocks * rows;
        inputs = 32 * blocks * groups * tokens;
        scales = 4 * blocks * groups * tokens;
    } else {
        /* GLSL covers up to four tokens per group. The Metal wire format
         * carries logical dimensions and leaves params[1..3] reserved. */
        tokens = u[1];
        u[1] = 0;
        if (!u[0] || !tokens || tokens > 64 || groups_y != (tokens + 3u) / 4u)
            fail("invalid BF16 dimensions");
        weights = 2ull * u[0] * rows;
        inputs = 4ull * u[0] * tokens;
    }
    uint32_t outputs = 4 * rows * tokens;
    GLint usage = 0;
    GLuint weight_id = binding(0, weights, &usage);
    GLuint input_id = binding(1, inputs, NULL);
    GLuint scale_id = scales ? binding(2, scales, NULL) : 0;
    GLuint output_id = binding(3, outputs, NULL);

    pthread_mutex_lock(&lock);
    Session *s = session(ctx);
    /* Only the application's immutable weight tiles can be reused. All
     * GL_DYNAMIC_COPY data is sent fresh, even at an identical GL address. */
    uint32_t key = usage == GL_STATIC_DRAW ? weight_id : 0;
    uint32_t send_weights = (uint32_t)weights;
    if (key) {
        for (size_t i = 0; i < s->tile_count; i++) {
            if (s->tiles[i].id != key) continue;
            if (s->tiles[i].bytes != weights) fail("static weight tile changed size");
            send_weights = 0;
            break;
        }
        // A guest may configure more cache than the host permits. Stream any
        // excess instead of aborting an otherwise valid inference session.
        if (send_weights && (s->tile_count == sizeof(s->tiles) / sizeof(s->tiles[0]) ||
                            s->cached_bytes + weights > s->cache_limit))
            key = 0;
    }

    const uint32_t request[12] = {
        MAGIC, kind, rows, tokens, u[0], u[1], u[2], u[3],
        send_weights, (uint32_t)inputs, (uint32_t)scales, key
    };
    send_all(s->fd, request, sizeof(request));
    send_buffer(s, weight_id, send_weights);
    send_buffer(s, input_id, (uint32_t)inputs);
    send_buffer(s, scale_id, (uint32_t)scales);
    receive_output(s, output_id, outputs);
    glBindBuffer(SSBO, (GLuint)previous);
    check_gl("restoring storage buffer");
    if (key && send_weights) {
        s->tiles[s->tile_count++] = (CachedTile){key, send_weights};
        s->cached_bytes += send_weights;
    }
    if (!send_weights) s->hits++;
    if (kind == Q8) s->q8++;
    else s->bf16++;
    pthread_mutex_unlock(&lock);
}
