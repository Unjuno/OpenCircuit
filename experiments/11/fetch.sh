#!/bin/bash
set -eu
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
for m in 14 31; do
  mkdir -p "$dir/$m"
  for f in model.safetensors config.json tokenizer.json; do
    curl -fsSL --retry 3 "https://huggingface.co/EleutherAI/pythia-${m}m/resolve/main/$f" -o "$dir/$m/$f"
  done
done
for i in 11 1342 84; do
  curl -fsSL --retry 3 "https://www.gutenberg.org/cache/epub/$i/pg$i.txt" -o "$dir/$i.txt"
done
sed "s| /tmp/| $dir/|" inputs.sha256 | sha256sum -c -
for f in 14 31 11.txt 1342.txt 84.txt; do
  if test -e /tmp/$f; then echo "Existing /tmp/$f, use a clean environment"; exit 1; fi
done
mv "$dir"/* /tmp/
