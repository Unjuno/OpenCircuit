Use the phase 70 checkpoints and phase 56 software. In this directory

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python run.py
    python policy.py
    python evaluate.py --save

The published incumbent is sufficient for incremental fitting. Use
python freeze.py only to reconstruct it in a clean copy. This also
regenerates the hash file and timing. Run python evaluate.py alone
for public recount. Use one writer for cached inference.
