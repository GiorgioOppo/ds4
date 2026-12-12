#!/bin/sh
# Run in a Debian ARM64 build environment with gcc, make, libgl-dev and libegl-dev.
set -eu
src=${DS4_SRC:-/src}
out=${OUTPUT:-/out}
base=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
test "$(uname -m)" = aarch64 || { echo "Expected Linux ARM64" >&2; exit 1; }
mkdir -p "$out"
cd "$out"
make -f "$base/Makefile" DS4_SRC="$src"
cc -O2 -Wall -Wextra -Werror -I"$src" "$base/../tests/qwen_tile.c" "$src/ds4_opengl.c" \
    -lEGL -lGL -lm -pthread -o qwen_tile
# Stage a complete matched set. The OCI archive supplies only the OS libraries.
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
cp "$src"/*.c "$src"/*.h "$src"/*.inc "$src"/Makefile "$build/"
cp -R "$src"/third_party "$build/"
mkdir "$build/tests"
cp "$src/tests/test_opengl.c" "$src/tests/test_opengl_state.inc" "$src/tests/bench_opengl.c" "$build/tests/"
make -C "$build" -j3 NATIVE_CPU_FLAG=-march=armv8.2-a+dotprod+fp16 \
    CPPFLAGS="-DDS4_METAL_GRAPH -I$base" opengl tests/test_opengl tests/bench_opengl
cp "$build/ds4-server" "$build/ds4-bench" "$build/tests/test_opengl" "$build/tests/bench_opengl" .
strip ds4-server ds4-bench test_opengl bench_opengl
sha256sum libds4metal.so qwen_tile ds4-server ds4-bench test_opengl bench_opengl > SHA256SUMS
