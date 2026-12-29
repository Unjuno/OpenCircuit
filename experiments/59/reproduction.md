Use phase 58 dependencies including its two input books. In this folder

    for i in 46 140 215 514; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    python -m unittest
    python run.py
    python evaluate.py --save

Use python evaluate.py for a text-free recount. Restart inference
with one writer. These Project Gutenberg editions of A Christmas Carol,
The Jungle, The Call of the Wild and Little Women use US public-domain
texts. Check local terms. No book text or model files are redistributed.
