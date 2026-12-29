Use phase 58 software and phase 11 weights. Fetch the Project Gutenberg
US public-domain editions of War and Peace (Maude translation) and The
Brothers Karamazov (Garnett translation). Check local terms. Source
books and weights stay outside Git.

    for i in 2600 28054; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    python -m unittest
    python run.py
    python evaluate.py --save

Run from this directory. Use a single writer to resume cached batches.
Only python evaluate.py is needed for CSV recount with NumPy.
