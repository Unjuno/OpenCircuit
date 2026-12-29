Use phase 62 software and phase 11 donors. Project Gutenberg US
public-domain editions of Don Quixote by John Ormsby and
the novel Middlemarch by George Eliot are fetched separately.
Check local usage terms. In this directory run

    for i in 996 145; do
      curl -fsSL https://www.gutenberg.org/cache/epub/$i/pg$i.txt -o /tmp/$i.txt
    done
    sha256sum -c inputs.sha256
    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python evaluate.py --save

Restart a single writer for cache reuse. Use python evaluate.py with
the phase 63 coefficients to recount the tracked CSVs.
