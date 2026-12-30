# Run from experiments/13

Use the [phase 11 software and weights](../11/reproduction.md).
Project Gutenberg US public domain editions are downloaded separately.
Check local usage terms. Use a clean temporary directory.

    sha256sum -c ../11/inputs.sha256
    for i in 1400 1661 98; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    python -m unittest
    python run.py
    python evaluate.py

Run as scripts from this directory. Stop on input hash mismatch.
The shared phase 11 helper reads ridge 10 from config.yaml. All other
settings are fixed in run.py and hypothesis.md. Rerun run.py with a
single writer to reuse complete cached batches. Only evaluate.py is
needed to recount the published audit. No weights or texts are included.
