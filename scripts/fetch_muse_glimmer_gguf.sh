#!/bin/sh
# Downloads Muse Glimmer 1.5 30B as a Q4_K GGUF file (15.7 GB): the weights Meta
# trained for 4 bits.
#
#     scripts/fetch_muse_glimmer_gguf.sh [DIR]    # default: models/muse-glimmer-1.5-30b-gguf
#     TENSOMITE_MUSE_GGUF=models/muse-glimmer-1.5-30b-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf crystal spec --release spec/muse_glimmer_spec.cr
set -eu
dir="${1:-models/muse-glimmer-1.5-30b-gguf}"
file="Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
mkdir -p "$dir"
[ -f "$dir/$file" ] || { curl -fsSL --retry 5 -o "$dir/$file.part" "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/$file" && mv "$dir/$file.part" "$dir/$file"; }
echo "$dir"
