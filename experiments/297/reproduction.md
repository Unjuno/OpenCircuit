From this folder use phase 70 files and 293 and 296 archives.
Run in a scratch copy in order.

    export OPENBLAS_NUM_THREADS=1
    python -m unittest
    python generate.py
    python run.py fit
    python run.py chosen
    python experiment.py
    python evaluate.py

The final step works offline. Use --save to refresh reports.
Counterfactual batches resume in /tmp with one writer.
Fit and chosen generation restart separately. Each stage has
its own checksum and resource record.
