#!/bin/sh
# Optional GGUF test after make opengl. Compare five single-token steps with 3+2.
set -eu
if [ "$#" -ne 1 ]; then
    echo "Usage: $0 Qwen4-35B-A3B-Q4_K-Routed-BF16.gguf" >&2
    exit 2
fi

tmp=$(mktemp -d "${TMPDIR:-/tmp}/ds4-gl-qwen4.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
printf '%s\n' 'The capital of Italy is Rome and the capital of France is Paris.' > "$tmp/prompt"
for chunk in 1 3; do
    dir="$tmp/$chunk"
    mkdir "$dir"
    DS4_BENCH_DECODE_LOGITS_HASH=1 DS4_BENCH_DECODE_LOGITS_DUMP="$dir/decode" \
        ./ds4-bench --opengl -m "$1" --prompt-file "$tmp/prompt" --teacher-forced-decode \
        --ctx-start 5 --ctx-max 5 --step-incr 1 --ctx-alloc 64 --gen-tokens 2 \
        --prefill-chunk "$chunk" --dump-frontier-logits-dir "$dir" 2>"$dir/log" \
        || { cat "$dir/log" >&2; exit 1; }
    cat "$dir/log" >&2
    if ! grep -q "OpenGL BF16 projection completed .* $chunk tokens)" "$dir/log" ||
       grep -q 'disabling offload' "$dir/log"; then
        echo "Missing OpenGL BF16 execution for chunk $chunk" >&2
        exit 1
    fi
    vocab=$(sed -n 's/^ *"vocab":\([0-9]*\),.*/\1/p' "$dir/frontier_000005.logits.json")
    if [ -z "$vocab" ] || [ ! -s "$dir/decode" ] || [ "$(wc -c < "$dir/decode")" -ne "$((8 * vocab))" ]; then
        echo "Incomplete logits for chunk $chunk" >&2
        exit 1
    fi
done

for file in frontier_000005.logits.json decode; do
    if ! cmp "$tmp/1/$file" "$tmp/3/$file"; then
        if command -v python3 >/dev/null; then
            python3 - "$tmp/1/$file" "$tmp/3/$file" <<'PY'
import array, json, pathlib, sys

def logits(path):
    data = pathlib.Path(path).read_bytes()
    return json.loads(data)["logits"] if path.endswith(".json") else array.array("f", data)

a, b = map(logits, sys.argv[1:])
print("Maximum absolute logit difference:", max(abs(x - y) for x, y in zip(a, b)))
PY
        fi
        exit 1
    fi
done
echo "Qwen4 OpenGL prefill and both forced decode steps match bit for bit."
