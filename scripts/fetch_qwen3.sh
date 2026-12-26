#!/bin/sh
# Downloads a Qwen3 model's weights and tokeniser from Hugging Face: Qwen3-4B
# (8 GB, in three shards) by default, or the one MODEL names.
#
#     scripts/fetch_qwen3.sh [DIR] [MODEL]    # default: models/qwen3-4b Qwen3-4B
#     scripts/fetch_qwen3.sh models/qwen3-0.6b Qwen3-0.6B
#     TENSOMITE_QWEN3_DIR=models/qwen3-4b crystal spec --release spec/gguf_spec.cr
set -eu
dir="${1:-models/qwen3-4b}"
model="${2:-Qwen3-4B}"
base="https://huggingface.co/Qwen/$model/resolve/main"
mkdir -p "$dir"
fetch() {
  [ -f "$dir/$1" ] || { curl -fsSL --retry 5 -o "$dir/$1.part" "$base/$1" && mv "$dir/$1.part" "$dir/$1"; }
}
for file in config.json generation_config.json tokenizer.json tokenizer_config.json; do fetch "$file"; done
# A model in one file has no index: only "not found" means that.
index=model.safetensors.index.json
if [ -f "$dir/$index" ] || [ "$(curl -sIL --retry 5 -o /dev/null -w '%{http_code}' "$base/$index")" != 404 ]; then
  fetch "$index"
  for file in $(grep -o 'model-[0-9]*-of-[0-9]*\.safetensors' "$dir/$index" | sort -u); do fetch "$file"; done
else
  fetch model.safetensors
fi
echo "$dir"
