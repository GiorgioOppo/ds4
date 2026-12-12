# Linux OpenGL compute

The experimental OpenGL build runs text inference on one device. For DeepSeek
V4 Flash and Pro, the host quantizes activations and a GLSL compute shader
runs dense Q8_0 projections during prompt prefill and token generation.
For Qwen4-35B-A3B, compute shaders handle large BF16 projections, routed
Q4_K experts, Gated DeltaNet (GDN) state updates and dense causal attention.
The host schedules layers, selects experts and retains the KV and recurrent
state between calls. It also handles convolution, normalizations, gates,
rotary embeddings, sparse attention and small projections.

The model still needs the host memory required by the CPU path. Transferring
weights and reading results back can cost more time than the shader saves.
For DeepSeek you can compare with `--cpu`. This build does not provide vision,
SSD expert streaming, MTP, DSpark, tensor parallelism or distributed inference.

## Build and check

Use a little-endian Linux system with a desktop OpenGL 4.3 core driver and EGL.
On Debian or Ubuntu, install the development packages and a runtime driver.
For Mesa, run these commands from the repository root.

```sh
sudo apt install build-essential libegl-dev libgl-dev libegl-mesa0 libgl1-mesa-dri
make -j4 opengl
make test-opengl
```

The test needs no GGUF. It compares Q8_0, BF16, Q4_K, GDN and attention
results against the CPU reference, first with the cache enabled and then
with it disabled. It checks Q4_K fallback when the weights cannot be
pinned, state continuity across chunks, the transition to sparse attention,
split rows and batches, odd block counts and context migration between
threads. A small synthetic session compares
prefill and decode logits through the embedding and output head, skipping
transformer blocks. Run `make bench-opengl` to measure the median of nine
warm projections, including input upload and synchronous output readback.
The BF16 loop and batch cases use the same eight input vectors.

On some ARM64 virtual machines GCC 12 misdetects native CPU features and
reports a target mismatch for `vdotq_s32`. If the CPU supports Armv8.2-A,
dot products and FP16, rebuild with explicit flags.

```sh
make -B -j4 opengl test-opengl NATIVE_CPU_FLAG=-march=armv8.2-a+dotprod+fp16
```

## Run

`make opengl` builds the CLI, server, agent, benchmark and evaluator. Each
uses OpenGL by default and accepts `--opengl`, `--backend opengl` or `--cpu`.
Use a supported [GGUF](MODELS.md) from this project.

```sh
./ds4 --opengl -m ds4flash.gguf --temp 0 -p "Explain mmap in a sentence."
./ds4 --cpu    -m ds4flash.gguf --temp 0 -p "Explain mmap in a sentence."
./ds4-server --opengl -m ds4flash.gguf --ctx 4096
```

## Qwen4 server

Use the [Qwen4-35B-A3B Q4_K model](QWEN4_35B.md). Leave the 38.15 GiB
n-gram table on disk, which is the default. Its other weights occupy about
23 GiB. Start the server from the build directory. The following example
uses a device with at least 24 GiB free for weights plus room for scratch,
the display and other applications. Lower the cache limit on smaller cards.

```sh
DS4_OPENGL_CACHE_MIB=24576 ./ds4-server --opengl -m gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf \
    --host 127.0.0.1 --port 8000 --ctx 2048
```

From a second terminal, send a short request. Look for
`OpenGL BF16 projection completed` and `OpenGL Q4_K routed experts completed`
in the server log. The second message confirms the first offloaded layer.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-chat","messages":[{"role":"user","content":"Capital of Italy? One word."}],"temperature":0,"presence_penalty":0,"max_tokens":5}'
```

Qwen4 processes at most 64 prompt tokens per chunk. A BF16 workgroup reuses
a row across up to four tokens. Routed tokens are grouped by expert. The
gate, up, SwiGLU, down and top-k reduction stages keep their intermediate
results in GPU buffers. Each GDN column advances in token order. Causal
attention sees only visible keys. The 35B indexer first discards a block
at 2,052 visible tokens, where the host takes over sparse attention.
Only the final prompt token produces logits.
Decode still processes one token per step. An exact prefix can reuse the
live session. A changed prefix requires replay. Saving Qwen4 KV state to
disk is unsupported. The CPU-only option permits Qwen4 inspection and
first-token diagnostics.

Use `--prefill-chunk 1` to compare against single-token scheduling. The
option takes precedence over `DS4_QWEN4_PREFILL_CHUNK`. Both are capped at
64 in this backend. Set `DS4_OPENGL_PROFILE=1` to log the start position,
token count and completed compute dispatches for each prefill chunk.

For a real GGUF check, run the following after `make opengl`. This compares
the full logits after a five-token prompt and two forced decode steps, using
chunk sizes one and three in separate runs.

```sh
tests/test_opengl_qwen4.sh gguf/Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf
```

External compute adapters that match GLSL source or validate dispatch
dimensions need updated kernels. BF16 dispatches use
`(rows, ceil(tokens / 4), 1)` with width and token count at uniform locations
0 and 1, compact F32 inputs `[tokens, width]` and outputs `[tokens, rows]`.
Q8_0 retains its original layout and 16-token dispatch limit.

For Linux ARM64 on Apple silicon, the [Apple Container bridge](../ds4-metal-bridge/README.md)
offers a projection adapter and a separate native Metal graph transport.
The latter keeps inference on the Mac and sends token IDs and logits through
the socket. Its throughput measures the Metal graph with a Linux front end.

## Driver and memory checks

Check the OpenGL version and renderer printed at startup. The runtime tries
the default EGL display, EGL devices and then the Mesa surfaceless platform.
It needs no visible window. If the renderer is `llvmpipe`, Mesa runs the
shader on the CPU unless a separate adapter intercepts the dispatch.
For a headless software check use
`EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 make test-opengl`.

The runtime caches up to 512 MiB of immutable weight tiles by default and
streams uncached dense projections. Set `DS4_OPENGL_CACHE_MIB` to a nonnegative
integer to change the limit, or to `0` to disable caching. Q4_K offload
requires room for all three expert matrices of a layer (432 MiB on the
35B model). Layers that do not fit use the grouped CPU implementation.
For this model the 40 expert layers and dense projections use about
21.1 GiB together. The limit controls application allocations and does
not reserve physical VRAM or detect available memory. Temporary buffers
are separate and bounded to 64 MiB each. If EGL or shader initialization
fails, startup stops. A dispatch failure during inference prints a warning,
recomputes the affected projection on the
CPU and disables further offload for that model.
