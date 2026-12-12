#ifndef DS4_GRAPH_PROTOCOL_H
#define DS4_GRAPH_PROTOCOL_H

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

/* Private, local ARM64 socket. No file names, offsets or code from the VM.
 * The launcher mounts the same GGUF read-only on both sides. */
#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error The graph transport requires little-endian peers
#endif
_Static_assert(sizeof(int) == 4 && sizeof(float) == 4, "Expected 32-bit tokens and logits");
enum { GRAPH_V1 = 0x31475344, GRAPH_PREFILL = 1, GRAPH_EVAL = 2, GRAPH_CTX = 2048 };
enum { GRAPH_MAGIC, GRAPH_CONTEXT, GRAPH_VOCAB, GRAPH_BYTES_LO, GRAPH_BYTES_HI,
       GRAPH_FINGERPRINT, GRAPH_HELLO_WORDS };

/* Catch accidental model mismatches without paging in the full model. */
static bool graph_hello(uint32_t *hello, uint32_t ctx, uint32_t vocab, int fd, uint64_t size) {
    unsigned char buf[4096];
    uint32_t hash = 2166136261u;
    if (size < sizeof(buf)) return false;
    for (unsigned i = 0; i <= 8; i++) {
        off_t offset = (off_t)((size - sizeof(buf)) / 8 * i);
        if (pread(fd, buf, sizeof(buf), offset) != sizeof(buf)) return false;
        for (size_t j = 0; j < sizeof(buf); j++) hash = (hash ^ buf[j]) * 16777619u;
    }
    hello[GRAPH_MAGIC] = GRAPH_V1;
    hello[GRAPH_CONTEXT] = ctx;
    hello[GRAPH_VOCAB] = vocab;
    hello[GRAPH_BYTES_LO] = (uint32_t)size;
    hello[GRAPH_BYTES_HI] = (uint32_t)(size >> 32);
    hello[GRAPH_FINGERPRINT] = hash;
    return true;
}

static bool graph_timeout(int fd) {
    struct timeval t = {.tv_sec = 120};
    return !setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof(t)) &&
           !setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof(t));
}

static bool graph_read(int fd, void *data, size_t size) {
    uint8_t *p = data;
    while (size) {
        ssize_t n = recv(fd, p, size, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        size -= (size_t)n;
    }
    return true;
}

static bool graph_write(int fd, const void *data, size_t size) {
    const uint8_t *p = data;
    while (size) {
        ssize_t n = send(fd, p, size, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        size -= (size_t)n;
    }
    return true;
}

#endif
