#ifndef DS4_GRAPH_CLIENT_H
#define DS4_GRAPH_CLIENT_H
#include "../graph-protocol.h"

/* Built only in the bridge's Linux image. Each connection owns exactly
 * one recurrent timeline. Refuse mismatched hosts before accepting HTTP. */
static int graph_connect(const char *path, int model, uint64_t size, int ctx, int vocab) {
    struct sockaddr_un addr = {.sun_family = AF_UNIX};
    uint32_t hello[GRAPH_HELLO_WORDS], reply[GRAPH_HELLO_WORDS];
    if (path[0] != '/' || strlen(path) >= sizeof(addr.sun_path) || ctx != GRAPH_CTX ||
        !graph_hello(hello, ctx, vocab, model, size)) return -1;
    strcpy(addr.sun_path, path);
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    if (!graph_timeout(fd) || connect(fd, (struct sockaddr *)&addr, sizeof(addr)) ||
        !graph_write(fd, hello, sizeof(hello)) || !graph_read(fd, reply, sizeof(reply)) ||
        memcmp(hello, reply, sizeof(hello))) {
        close(fd);
        return -1;
    }
    fprintf(stderr, "ds4: Qwen4 graph on remote Metal, ctx=%d vocab=%d (GL projections bypassed)\n",
            ctx, vocab);
    return fd;
}

static bool graph_step(int fd, uint32_t op, uint32_t pos, const int *tokens, uint32_t n,
                       float *logits, uint32_t vocab) {
    uint32_t h[] = {op, pos, n}, reply[3];
    return graph_write(fd, h, sizeof(h)) && graph_write(fd, tokens, n * sizeof(int)) &&
           graph_read(fd, reply, sizeof(reply)) && !memcmp(h, reply, sizeof(h)) &&
           graph_read(fd, logits, (size_t)vocab * sizeof(float));
}
#endif
