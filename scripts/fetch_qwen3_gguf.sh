#!/bin/sh
# Downloads Qwen3 4B as a Q8_0 GGUF file (4.3 GB), as Qwen publishes it, or
# the size MODEL names, such as Qwen3-0.6B.
#
#     scripts/fetch_qwen3_gguf.sh [DIR] [MODEL]    # default: models/qwen3-4b-gguf Qwen3-4B
#     TENSOMITE_QWEN3_GGUF=models/qwen3-4b-gguf/Qwen3-4B-Q8_0.gguf crystal spec --release spec/gguf_spec.cr
set -eu
dir="${1:-models/qwen3-4b-gguf}"
model="${2:-Qwen3-4B}"
file="$model-Q8_0.gguf"
mkdir -p "$dir"
[ -f "$dir/$file" ] || { curl -fsSL --retry 5 -o "$dir/$file.part" "https://huggingface.co/Qwen/$model-GGUF/resolve/main/$file" && mv "$dir/$file.part" "$dir/$file"; }
echo "$dir"
