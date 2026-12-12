#!/usr/bin/env python3
"""Exercise an already running ds4-metal-host: python3 tests/protocol.py SOCKET"""

import socket
import struct
import sys
import time

MAGIC = 0x314D5344
KEY = 7
WEIGHTS = struct.pack("<2H", 0x4000, 0xBF80)  # BF16 row [2, -1]


def header(nw=4, nx=8, magic=MAGIC, tokens=1):
    return struct.pack("<12I", magic, 2, 1, tokens, 2, 0, 0, 0, nw, nx, 0, KEY)


FRAME = header() + WEIGHTS + struct.pack("<2f", 3, 4)


def receive(sock, size):
    data = bytearray()
    while len(data) < size:
        part = sock.recv(size - len(data))
        if not part:
            raise ValueError("short reply")
        data.extend(part)
    return data


def check_reply(sock, result=None):
    magic, status, size = struct.unpack("<3I", receive(sock, 12))
    if magic != MAGIC or status != int(result is None) or not 0 < size <= 1024:
        raise ValueError(f"unexpected reply header {magic:#x}, {status}, {size}")
    body = receive(sock, size)
    if result is None:
        if sock.recv(1):
            raise ValueError("extra data after error")
    elif body != struct.pack("<" + "f" * len(result), *result):
        raise ValueError(f"expected BF16 projection {result}, got {body.hex()}")


def test(path, case):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(5)
        sock.connect(path)
        if case == "fragmented request and cache hit":
            # Split within the header, weights and FP32 input.
            for part in (FRAME[:5], FRAME[5:49], FRAME[49:55], FRAME[55:]):
                sock.sendall(part)
                time.sleep(0.005)
            check_reply(sock, [2])
            # Reuse the same weight tile across a full prefill and decode.
            batch = [float(t) for t in range(128)]
            sock.sendall(header(nw=0, nx=512, tokens=64) + struct.pack("<128f", *batch))
            check_reply(sock, [2 * t - 1 for t in range(64)])
            sock.sendall(header(nw=0) + struct.pack("<2f", 1, 5))
            check_reply(sock, [-3])
            return
        if case == "fresh session":
            sock.sendall(FRAME)
            check_reply(sock, [2])
            return
        # Header-only rejections leave no unread request bytes in the socket.
        if case == "duplicate key":
            sock.sendall(FRAME)
            check_reply(sock, [2])
            sock.sendall(header())
        elif case == "unknown key":
            sock.sendall(header(nw=0))
        elif case == "bad magic":
            sock.sendall(header(magic=0))
        elif case == "invalid input size":
            sock.sendall(header(nx=4) + WEIGHTS + struct.pack("<f", 3))
        elif case == "short batch":
            sock.sendall(header(tokens=2) + WEIGHTS + struct.pack("<2f", 3, 4))
        elif case == "excessive batch":
            sock.sendall(header(tokens=65))
        elif case == "truncated request":
            sock.sendall(FRAME[:-1])
            sock.shutdown(socket.SHUT_WR)
            try:
                if not sock.recv(1, socket.MSG_PEEK):
                    return
            except ConnectionResetError:
                return
        else:
            raise ValueError("unknown test case")
        check_reply(sock)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: protocol.py SOCKET")
    # Reuse KEY on independent connections to catch cache leaks and verify
    # recovery after every rejected request.
    cases = ["fragmented request and cache hit"]
    for bad in ("unknown key", "duplicate key", "bad magic", "invalid input size",
                "short batch", "excessive batch", "truncated request"):
        cases.extend([bad, "fresh session"])
    for case in cases:
        try:
            test(sys.argv[1], case)
        except (OSError, ValueError) as exc:
            sys.exit(f"protocol: {case}: {exc}")
    print(f"DS4 Metal protocol passed ({len(cases)} connections, cache isolation and error recovery)")
