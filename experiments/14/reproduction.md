# Run from experiments/14

Follow phase 13 input setup first. Obtain the additional
[Apache-2.0 checkpoint](https://huggingface.co/EleutherAI/pythia-70m)
and US public domain Gutenberg texts. Check local terms.

    mkdir -p /tmp/70
    for f in config.json tokenizer.json model.safetensors; do
      curl -fsSL https://huggingface.co/EleutherAI/pythia-70m/resolve/main/$f -o /tmp/70/$f
    done
    for i in 74 174; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    python run.py
    python evaluate.py

Check all hashes before use. No weight redistribution. Use the same
temporary cache precautions and dependencies as phase 13. Recount
published decisions with evaluate.py alone.
