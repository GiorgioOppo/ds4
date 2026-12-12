# DS4 on Apple Container

The Linux ARM64 server can use two different backends on an Apple silicon Mac.
Both use a private Unix socket and publish HTTP on 127.0.0.1:18080.

| Command | Inference | Data crossing the VM boundary |
|---|---|---|
| `./run graph` | Native Metal graph on the Mac, including Q4_K experts, attention and recurrent state | Token IDs and one vector of logits per chunk or decode step |
| `./run server` | Linux host scheduling with a Metal adapter for OpenGL BF16 and Q8_0 projections | Input and output tensors for every projection, plus uncached weights |

Use `graph` for Qwen4 chat on Apple silicon. Use `server` to exercise the
projection adapter. For a Linux machine with its own GPU see the
[native OpenGL instructions](../docs/OPENGL.md).

## Build and run

Use an Apple silicon Mac with Xcode command line tools, Python 3 and Apple
Container. Run these commands from this directory. The host test needs no VM.

```sh
./run host-test
./run build
```

The build uses a temporary Debian ARM64 container to compile the guest
library, tests, benchmark and DS4 server. Rerun it after changing DS4 sources.
Changes to the two intercepted shaders require reviewing their Metal kernels and
updating the source hashes in `guest/shaders.sh`.

For the runtime, use an existing Apple Container service with a local ARM64
image containing Debian Bookworm, EGL and Mesa. For example, build the image
from this directory with the Apple Container CLI.

```sh
container system start
container build -t ds4-gl-runtime:bookworm -f Dockerfile .
./run check
./run bench
./run mesa
```

Set `DS4_GL_RUNTIME_IMAGE` to select another compatible local image.
If you have the original `ds4-opengl-3547ef9.tar` runtime, setting
`DS4_GL_RUNTIME_TAR` to its absolute path instead uses the SHA-256 verified
archive. In either case the launcher runs the newly built programs from
the read-only `/ds4driver` mount. Without a CLI in PATH the launcher can
extract the signed Apple Container 1.7.1 package for a temporary service.
VM setup may need network access to obtain the kernel and init image.

## Qwen4 with native Metal graph execution

Run one full model at a time. From this directory, verify numerical parity
and then start the server.

```sh
model=/absolute/path/to/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
./run graph-check "$model"
./run graph "$model"
```

In another terminal, run `python3 tests/chat.py`. Use Ctrl+C to stop the
server. Check for `backend=metal-graph` and `ds4-graph: Metal prefill` in
the logs. The graph mode bypasses EGL and the projection adapter. It links
the same Metal engine used by the macOS server. Linux handles the API,
tokenization, sampling, stop conditions and streaming. It maps the same
read-only model for metadata and vocabulary access and skips weight warmup.
Only the Mac warms the weights. The 4 GiB VM does not contain a second
resident copy of the model.

The transport supports a single text session with a 2,048-token context.
The Mac validates the protocol, vocabulary, context, file size and a sampled
GGUF fingerprint before accepting token IDs. The launcher fixes the model
path. A changed prefix starts at position zero and resets the host state.
The client invalidates its checkpoint on a broken connection. Restart the
launcher after a transport failure. Each reply includes all 248,320 FP32
logits, about 970 KiB. That transfer still adds latency during decode.

`graph-check` runs the macOS and Linux benchmarks sequentially and compares
the complete logits of a five-token prefill and two teacher-forced decode
steps. It also checks malformed requests, reset, prefix extension and replay.

## Qwen4 with the OpenGL projection adapter

Mesa manages EGL, programs and storage buffers. The adapter verifies the GLSL
sources and routes just BF16 and Q8_0 projections to Metal. The host caches
immutable weight tiles and reuses input and output buffers. Aligned BF16
prefill uses 2×2 tiles with compensated FP32 sums and FMA residuals. Results
may differ slightly from FP64 GLSL. Attention, recurrent state and Q4_K
experts run on the CPU in this mode. The `mesa` test runs the Linux GLSL
shaders directly on the software renderer, including those three stages.

Run one full model at a time. The following commands compare the logits of
single-token and batched prefill, then start the server on localhost.

```sh
model=/absolute/path/to/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
./run parity "$model"
./run server "$model"
```

In another terminal, run `python3 tests/chat.py` from this directory.
Use Ctrl+C to stop the server. For single-token prefill set
`DS4_QWEN4_PREFILL_CHUNK=1`. The server logs completed dispatches per
prompt chunk. Look for `Metal completed BF16` after the server starts to
confirm actual GPU use. Mesa may still report `llvmpipe` inside the VM.

## Timing example

On an M1 Max with 64 GiB of unified memory, each server ran the three
`tests/chat.py` prompts three times. These results use the third prompt
(45 input tokens, 20 generated tokens, zero prefix reuse) and divide total
tokens by total server time for each phase. All runs used the Q4_K routed
GGUF, a 2,048-token context and warm weights. Model startup is excluded.

| Backend | VM | Prefill tokens/s | Decode tokens/s | Prefill round trips |
|---|---|---:|---:|---:|
| Native macOS Metal | — | 187.5 | 33.2 | 0 |
| Linux server with Metal graph | 4 vCPUs, 4 GiB | 174.2 | 21.5 | 1 |
| Linux OpenGL projection adapter | 6 vCPUs, 32 GiB | 7.64 | 1.57 | 500 |

These are short-prompt measurements. Neither VM configuration measures
native OpenGL throughput on a physical Linux GPU.
