#!/usr/bin/env bash
set -euo pipefail
for name in SmolLM2-135M SmolLM2-135M-Instruct; do
    mkdir -p "/tmp/$name"
    for file in config.json tokenizer.json model.safetensors; do
        target="/tmp/$name/$file"
        if ! test -e "$target"; then
            curl -fLsS --retry 2 "https://huggingface.co/HuggingFaceTB/$name/resolve/main/$file" -o "$target.partial"
            mv "$target.partial" "$target"
        fi
    done
done
sha256sum -c inputs.sha256
