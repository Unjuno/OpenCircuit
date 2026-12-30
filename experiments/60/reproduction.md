Use the phase 11 models and phase 39 software. From this folder

    for i in 160 730 766 134; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    python -m unittest
    python run.py
    python evaluate.py --save

Use python evaluate.py for public recount. Restart inference with
a single writer for cache reuse. Project Gutenberg US public-domain
editions of The Awakening and Selected Short Stories, Oliver Twist,
David Copperfield, and Maria are not redistributed. Check local terms.
