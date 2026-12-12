#!/usr/bin/env python3
"""Compare the complete vocabulary at prefill and both forced decode steps."""
import array
import json
import math
from pathlib import Path
import socket
import struct
import sys


def load(directory):
    source = json.loads((directory / "frontier_000005.logits.json").read_text())
    prefill = array.array("f", source["logits"])
    decode = array.array("f", (directory / "decode").read_bytes())
    vocab = source["vocab"]
    if len(prefill) != vocab or len(decode) != 2 * vocab or vocab != 248320:
        raise ValueError(f"{directory}: incomplete Qwen4 logits")
    if not all(math.isfinite(v) for row in (prefill, decode) for v in row):
        raise ValueError(f"{directory}: nonfinite logits")
    return prefill, decode


root = Path(sys.argv[1])
native = load(root / "native")
guest = load(root / "guest")
for step, a, b in zip(("prefill", "decode"), native, guest):
    if a.tobytes() != b.tobytes():
        delta = max(abs(x - y) for x, y in zip(a, b))
        raise SystemExit(f"{step}: native Metal and guest differ (max absolute error {delta})")
    print(f"Qwen4 graph {step}: {len(a):,} float32 logits match native Metal bit for bit")


# Test connection isolation and reset/extend semantics on the same host used
# above. The wire format is fixed to little-endian 32-bit words.
model = Path(sys.argv[2])
size = model.stat().st_size
fingerprint = 2166136261
with model.open("rb") as f:
    for i in range(9):
        f.seek((size - 4096) // 8 * i)
        for byte in f.read(4096):
            fingerprint = ((fingerprint ^ byte) * 16777619) & 0xFFFFFFFF
vocab = len(native[0])
hello = struct.pack("<IIIQI", 0x31475344, 2048, vocab, size, fingerprint)


def connect():
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(30)
    sock.connect(str(root / "gpu.sock"))
    return sock


def receive(sock, size):
    result = bytearray()
    while len(result) < size:
        data = sock.recv(size - len(result))
        if not data:
            raise ValueError("Incomplete graph reply")
        result.extend(data)
    return bytes(result)


def handshake(sock):
    sock.sendall(hello)
    if receive(sock, len(hello)) != hello:
        raise ValueError("Graph handshake failed")


def step(sock, op, pos, tokens):
    header = struct.pack("<III", op, pos, len(tokens))
    sock.sendall(header + struct.pack(f"<{len(tokens)}I", *tokens))
    if receive(sock, len(header)) != header:
        raise ValueError("Wrong graph response")
    return receive(sock, vocab * 4)


with connect() as sock:
    sock.sendall(hello[:-1] + bytes([hello[-1] ^ 1]))
    if sock.recv(1):
        raise ValueError("Mismatched GGUF accepted")
for invalid in [(1, 0, 2048), (1, 0, 0), (2, 0, 1), (2, 1, 1), (3, 0, 1), (1, 0, 1, vocab)]:
    with connect() as sock:
        handshake(sock)
        sock.sendall(struct.pack(f"<{len(invalid)}I", *invalid))
        if sock.recv(1):
            raise ValueError(f"Bad request accepted: {invalid}")
with connect() as sock:
    handshake(sock)
    first = step(sock, 1, 0, [11, 12, 13])
    second = step(sock, 1, 3, [14, 15])
    third = step(sock, 2, 5, [16])
    step(sock, 1, 0, [17, 18])
    if (first != step(sock, 1, 0, [11, 12, 13]) or
            second != step(sock, 1, 3, [14, 15]) or third != step(sock, 2, 5, [16])):
        raise ValueError("Reset or extension changed logits")
print("Graph protocol passed invalid frames, checkpoint extension, reset and replay")
