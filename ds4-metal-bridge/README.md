# Apple Container bridge for DS4 OpenGL

This experimental adapter routes DS4's BF16 and Q8_0 compute dispatches from
Linux ARM64 to Metal on an Apple silicon Mac. Mesa still manages EGL, programs
and storage buffers. The guest checks the exact GLSL sources and sends numeric
tensors over a private Unix socket. The host keeps immutable weight tiles in
Metal buffers for the lifetime of the connection.

BF16 handles up to 64 tokens per dispatch. On Apple silicon the kernel uses
compensated FP32 sums and FMA residuals. Results may differ slightly from
the FP64 GLSL kernel. Attention, recurrent state and routed Q4_K experts
remain on the CPU in Linux.

## Build and run

Use an Apple silicon Mac with Xcode command line tools, Python 3 and Apple
Container. Run these commands from this directory. The host test needs no VM.

```sh
./run host-test
./run build
```

The build uses a temporary Debian ARM64 container to compile the guest
library, tests, benchmark and DS4 server. Rerun it after changing DS4 sources.
Changes to the shaders require reviewing the corresponding Metal kernels and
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

## Qwen4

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

In one M1 Max test with 6 vCPUs, a 32 GiB VM, a 2048-token context and
warm weights, a 45-token prompt took 6.57 seconds and 500 dispatches.
The previous single-token implementation at `3547ef9` took 32.62 seconds
and required 22,158 dispatches. Generating 20 tokens took 14.19 seconds
versus 15.91 seconds previously. Short answers varied more, including
a slower two-token decode on the first request.
