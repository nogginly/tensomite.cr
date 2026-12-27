#!/bin/sh
# Downloads Gemma 4 12B Instruct as a Q4_0 GGUF file (7.2 GB): the weights
# Google trained for 4 bits, with the embeddings at Q8_0.
#
#     scripts/fetch_gemma4_gguf.sh [DIR]    # default: models/gemma-4-12b-it-gguf
#     TENSOMITE_GEMMA4_GGUF=models/gemma-4-12b-it-gguf/gemma-4-12B-it-Q4_0.gguf crystal spec --release spec/gemma_spec.cr
set -eu
dir="${1:-models/gemma-4-12b-it-gguf}"
file="gemma-4-12B-it-Q4_0.gguf"
mkdir -p "$dir"
[ -f "$dir/$file" ] || { curl -fsSL --retry 5 -o "$dir/$file.part" "https://huggingface.co/ggml-org/gemma-4-12B-it-GGUF/resolve/main/$file" && mv "$dir/$file.part" "$dir/$file"; }
echo "$dir"
