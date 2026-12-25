#!/bin/sh
# Downloads Ministral 3 3B Instruct's text model as a Q8_0 GGUF file (3.7 GB),
# as Mistral publishes it.
#
#     scripts/fetch_ministral_gguf.sh [DIR]    # default: models/ministral-3-3b-instruct-gguf
#     TENSOMITE_MINISTRAL_GGUF=models/ministral-3-3b-instruct-gguf/Ministral-3-3B-Instruct-2512-Q8_0.gguf crystal spec spec/gguf_spec.cr
set -eu
dir="${1:-models/ministral-3-3b-instruct-gguf}"
file="Ministral-3-3B-Instruct-2512-Q8_0.gguf"
mkdir -p "$dir"
[ -f "$dir/$file" ] || curl -fsSL -o "$dir/$file" "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF/resolve/main/$file"
echo "$dir"
