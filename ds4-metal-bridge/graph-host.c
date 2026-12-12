/* One private Metal inference timeline for an Apple Container DS4 server.
 * The VM keeps tokenization, sampling and HTTP. On reconnect discard all KV. */
#include "ds4.h"
#include "graph-protocol.h"
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/stat.h>

static void serve(int fd, ds4_session *session, const uint32_t *expected, float *logits) {
    uint32_t hello[GRAPH_HELLO_WORDS];
    if (!graph_timeout(fd) || !graph_read(fd, hello, sizeof(hello)) ||
        memcmp(hello, expected, sizeof(hello))) {
        fprintf(stderr, "ds4-graph: rejected graph version, context or model mismatch\n");
        return;
    }
    const int vocab = hello[GRAPH_VOCAB];
    ds4_session_invalidate(session);
    if (!graph_write(fd, hello, sizeof(hello))) return;
    int tokens[GRAPH_CTX];
    for (;;) {
        /* No deadline while idle, but bound a partially received request. */
        struct pollfd p = {.fd = fd, .events = POLLIN};
        if (poll(&p, 1, -1) < 0) {
            if (errno == EINTR) continue;
            return;
        }
        uint32_t h[3];
        if (!graph_read(fd, h, sizeof(h))) return;
        const uint32_t op = h[0], pos = h[1], n = h[2];
        if ((op != GRAPH_PREFILL && op != GRAPH_EVAL) ||
            pos >= GRAPH_CTX || !n || n > GRAPH_CTX - pos ||
            (pos && pos != (uint32_t)ds4_session_pos(session)) ||
            (op == GRAPH_EVAL && (!pos || n != 1)) ||
            (op == GRAPH_PREFILL && pos + n >= GRAPH_CTX)) {
            fprintf(stderr, "ds4-graph: invalid operation or checkpoint\n");
            return;
        }
        if (!graph_read(fd, tokens + pos, n * sizeof(int))) return;
        for (uint32_t i = pos; i < pos + n; i++)
            if ((unsigned)tokens[i] >= (unsigned)vocab) return;
        char err[256] = {0};
        if (!pos) ds4_session_invalidate(session);
        ds4_tokens prompt = {.v = tokens, .len = (int)(pos + n), .cap = GRAPH_CTX};
        int rc = op == GRAPH_EVAL
            ? ds4_session_eval(session, tokens[pos], err, sizeof(err))
            : ds4_session_sync(session, &prompt, err, sizeof(err));
        if (rc || ds4_session_pos(session) != prompt.len ||
            ds4_session_copy_logits(session, logits, vocab) != vocab) {
            fprintf(stderr, "ds4-graph: Metal inference failed at %u: %s\n", pos, err);
            return;
        }
        if (op == GRAPH_PREFILL)
            fprintf(stderr, "ds4-graph: Metal prefill start=%u tokens=%u logits=%d\n", pos, n, vocab);
        if (!graph_write(fd, h, sizeof(h)) ||
            !graph_write(fd, logits, (size_t)vocab * sizeof(float))) return;
    }
}

int main(int argc, char **argv) {
    struct sockaddr_un addr = {.sun_family = AF_UNIX};
    if (argc != 3 || argv[1][0] != '/' || strlen(argv[1]) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "Usage: ds4-graph-host /private/socket model.gguf\n");
        return 2;
    }
    strcpy(addr.sun_path, argv[1]);
    umask(0077);
    signal(SIGPIPE, SIG_IGN);
    ds4_engine_options options = {
        .model_path = argv[2], .backend = DS4_BACKEND_METAL, .warm_weights = true,
        .context_size = GRAPH_CTX, .power_percent = 100
    };
    ds4_engine *engine = NULL;
    ds4_session *session = NULL;
    if (ds4_engine_open(&engine, &options) || !ds4_engine_is_qwen4_35b(engine) ||
        ds4_session_create(&session, engine, GRAPH_CTX)) {
        fprintf(stderr, "ds4-graph: requires a Qwen4-35B-A3B Metal session\n");
        return 1;
    }
    const int vocab = ds4_engine_vocab_size(engine);
    int model = open(argv[2], O_RDONLY);
    struct stat st;
    uint32_t hello[GRAPH_HELLO_WORDS];
    if (model < 0 || fstat(model, &st) || !graph_hello(hello, GRAPH_CTX, vocab, model, st.st_size))
        return 1;
    close(model);
    float *logits = malloc((size_t)vocab * sizeof(float));
    const int listener = socket(AF_UNIX, SOCK_STREAM, 0);
    if (!logits || listener < 0 || bind(listener, (struct sockaddr *)&addr, sizeof(addr)) ||
        chmod(argv[1], 0600) || listen(listener, 1)) {
        perror("ds4-graph: startup");
        return 1;
    }
    fprintf(stderr, "ds4-graph: ready on Metal, ctx=%d vocab=%d\n", GRAPH_CTX, vocab);
    for (;;) {
        int fd = accept(listener, NULL, NULL);
        if (fd < 0) {
            if (errno == EINTR) continue;
            perror("ds4-graph: accept");
            return 1;
        }
        serve(fd, session, hello, logits);
        close(fd);
    }
}
