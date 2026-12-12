#!/usr/bin/env python3
"""Read just GGUF metadata and 256 rows of Qwen4's BF16 output projection."""

import hashlib
import os
import struct
import sys

WIDTH, VOCAB, ROWS = 2048, 248320, 256
BF16 = 30
MAX_METADATA = 64 << 20
# Scalar GGUF value type -> byte width. Strings (8) and arrays (9) vary.
SCALARS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_tile(stream):
    def take(n):
        if n > MAX_METADATA - stream.tell():
            raise ValueError("GGUF metadata exceeds inspection limit")
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF metadata")
        return data

    def u32():
        return struct.unpack("<I", take(4))[0]

    def u64():
        return struct.unpack("<Q", take(8))[0]

    def string():
        return take(u64())

    def skip(kind, count):
        if kind == 8:
            if count > 2_000_000:
                raise ValueError("too many GGUF strings")
            for _ in range(count):
                string()
        elif kind in SCALARS:
            take(SCALARS[kind] * count)
        else:
            raise ValueError(f"unsupported GGUF metadata type {kind}")

    if take(4) != b"GGUF" or u32() != 3:
        raise ValueError("expected GGUF v3")
    tensors, keys = u64(), u64()
    if not (0 < tensors <= 100000 and 0 < keys <= 100000):
        raise ValueError("invalid GGUF header counts")

    fields = {}
    for _ in range(keys):
        key, kind = string(), u32()
        if key in fields:
            raise ValueError("duplicate GGUF metadata field")
        if kind == 8:
            fields[key] = string()
        elif kind == 4:
            fields[key] = u32()
        elif kind == 9:
            skip(u32(), u64())
        else:
            skip(kind, 1)
    if (fields.get(b"general.architecture") != b"qwen4exp" or
            fields.get(b"qwen4exp.embedding_length") != WIDTH or
            fields.get(b"qwen4exp.block_count") != 41):
        raise ValueError("expected Qwen4-35B-A3B")
    alignment = fields.get(b"general.alignment", 32)
    if not isinstance(alignment, int) or not 1 <= alignment <= 65536 or alignment & (alignment - 1):
        raise ValueError("invalid GGUF alignment")

    offset = None
    for _ in range(tensors):
        name, ndim = string(), u32()
        if not 1 <= ndim <= 4:
            raise ValueError("invalid tensor dimension count")
        dims = tuple(u64() for _ in range(ndim))
        kind, relative = u32(), u64()
        if name == b"output.weight":
            if offset is not None or dims != (WIDTH, VOCAB) or kind != BF16 or relative % alignment:
                raise ValueError("invalid or duplicate output.weight tensor")
            offset = relative
    if offset is None:
        raise ValueError("missing output.weight")
    start = ((stream.tell() + alignment - 1) // alignment) * alignment + offset
    if start + 2 * WIDTH * VOCAB > os.fstat(stream.fileno()).st_size:
        raise ValueError("output.weight extends beyond EOF")
    stream.seek(start)
    tile = stream.read(2 * WIDTH * ROWS)
    if len(tile) != 2 * WIDTH * ROWS:
        raise ValueError("truncated output.weight tile")
    return tile, start


def main():
    if len(sys.argv) != 3:
        sys.exit("usage: extract_tile.py MODEL_PATH TILE_PATH")
    with open(sys.argv[1], "rb") as model:
        tile, offset = read_tile(model)
    # Use a new path in a private temporary directory. Never replace a file.
    fd = os.open(sys.argv[2], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(tile)
    print(f"Qwen4-35B-A3B output.weight BF16 rows [0,{ROWS}) x {WIDTH}, "
          f"offset={offset}, bytes={len(tile)}, sha256={hashlib.sha256(tile).hexdigest()}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f"extract_tile: {exc}")
