# Phase 65 · Unseen head pairs

    tail /tmp/log65
    ps -C python -o pid,etime,cmd
    git status -sb

In experiments/65 restart python run.py only if audit.csv is missing
and no writer is running. Reuse cached batches. Then run

    OPENBLAS_NUM_THREADS=1 python evaluate.py --save

Require six positive Spearman correlations passing the blocked
permutation rule. Review joint vs anchor hits and signed MSE
independently. Archive analysis, extend checks and update PR 1.
Next distinguish predictable magnitude from beneficial action.
