Use phase 62 software and phase 11 weights. From here

    for i in 3207 135; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py --save

For public recount run python evaluate.py alone. Inference supports
single-writer batch recovery. The two US public-domain Project
Gutenberg texts, Leviathan and Les Misérables (Hapgood translation),
are accessed separately. Check applicable local terms.
