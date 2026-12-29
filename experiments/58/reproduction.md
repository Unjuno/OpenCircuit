Use the phase 11 donors and phase 56 software. From here

    for i in 158 768; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python policy.py
    python evaluate.py --save

The editions of [Emma](https://www.gutenberg.org/ebooks/158) and
[Wuthering Heights](https://www.gutenberg.org/ebooks/768) are US
public-domain texts. Check local terms. Source text stays outside
Git. The inference script checks input hashes. If a current edition
differs, use matching archival inputs or treat a rerun as a new study.
Use one writer for cached inference. For public CSV recount run
python evaluate.py alone.
