#!/usr/bin/env python3
"""Check three Qwen4 responses on a local server, including streaming."""

import argparse
import http.client
import json
import sys
import time
from contextlib import closing

MODEL = "qwen4-35b-a3b-chat"
CASES = (
    ("Capital of Italy? One word.", "Rome", 5, False),
    ("Quanto fa 12 × 7? Solo il numero.", "84", 5, False),
    ("Scrivi i numeri da 1 a 10, separati da virgole, senza spazi.",
     "1,2,3,4,5,6,7,8,9,10", 40, True),
)


def request(port, path, payload=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    with closing(conn):
        if payload is None:
            conn.request("GET", path)
        else:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            conn.request("POST", path, data, {"Content-Type": "application/json"})
        with conn.getresponse() as resp:
            if resp.status != 200:
                raise ValueError(f"{path} HTTP {resp.status} {resp.read(512)!r}")
            if payload and payload["stream"]:
                yield from events(resp)
            else:
                yield json.load(resp)


def events(resp):
    for line in resp:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        yield json.loads(data)
    raise ValueError("Stream interrotto prima di [DONE]")


def check_chat(port, prompt, expected, limit, stream):
    payload = dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                   think=False, temperature=0, presence_penalty=0,
                   max_tokens=limit, stream=stream)
    if stream:
        payload["stream_options"] = {"include_usage": True}
    print(prompt, flush=True)
    start = time.monotonic()
    first = reason = usage = None
    content = []
    for part in request(port, "/v1/chat/completions", payload):
        usage = part.get("usage") or usage
        for choice in part["choices"]:
            reason = choice.get("finish_reason") or reason
            text = choice["delta" if stream else "message"].get("content")
            if text:
                if stream and first is None:
                    first = time.monotonic() - start
                content.append(text)
    elapsed = time.monotonic() - start
    answer = "".join(content).strip()
    print(f"  HTTP 200   {elapsed:.3f} s   {answer!r}   finish_reason={reason}")
    if first is not None:
        print(f"  Primo contenuto dopo {first:.3f} s")
    if not usage:
        raise ValueError("Risposta senza conteggi dei token")
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens")
    print(f"  Token in ingresso {usage['prompt_tokens']}, generati "
          f"{usage['completion_tokens']}, riusati dal prompt {cached}")
    if cached:
        print("  Attenzione, il prefill ha riusato parte del prompt.")
    if reason != "stop" or answer != expected:
        raise ValueError(f"Risposta attesa {expected!r} con finish_reason=stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18080, help="Porta locale del server DS4")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Porta non valida")
    models, = request(args.port, "/v1/models")
    if MODEL not in {m["id"] for m in models["data"]}:
        raise ValueError(f"{MODEL} assente in /v1/models")
    for case in CASES:
        check_chat(args.port, *case)
    print("3/3 risposte corrette. Verifica prefill e utilizzo di Metal nel log del server.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Test chat fallito — {exc}")
