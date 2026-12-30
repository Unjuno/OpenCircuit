Use the phase 62 software and donor checkpoints. From this directory

    for i in 829 7300; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py --save

Restart inference with one writer to reuse completed batches. Recount
with python evaluate.py on the tracked audit alone. Project Gutenberg
US public-domain editions of Gulliver's Travels and Woman and the
Republic are downloaded separately. Check local terms.
