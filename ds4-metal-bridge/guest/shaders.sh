#!/bin/sh
# Extract only the two literal GLSL strings for the batched OpenGL backend.
# Hash decoded GLSL, not its C spelling. Never compile arbitrary source from the mount.
set -eu
export LC_ALL=C
source_file=$1
shader() {
    name=$1
    expected=$2
    literal=$(sed -n "/^static const char \\*${name}_source =\$/,/^    \".*\";\$/p" "$source_file" |
        sed -e '1d' -e 's/^    "//' -e 's/\\n";\{0,1\}$//')
    digest=$(printf '%s\n' "$literal" | sha256sum)
    if [ "${digest%% *}" != "$expected" ]; then
        echo "ds4-metal: unsupported $name shader in $source_file" >&2
        exit 1
    fi
    printf 'static const char %s_source[] =\n' "$name"
    printf '%s\n' "$literal" | awk '{ printf "\"%s\\n\"\n", $0 }'
    printf ';\n'
}

shader q8 ab19a38b07fabb1d5eff14ce92e6bbd82138662449ce839d37f7f8d2cbf24bbc
shader bf16 54c849fefbee0e9122b4513813f7f2987148e2ce67e52560122dacbc13cb3704
