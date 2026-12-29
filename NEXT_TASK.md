# Phase 71 · Incremental capability

    tail /tmp/log71
    tail /tmp/gate71
    ps -eo pid,etime,cmd | grep -E 'python (run|policy|evaluate).py|kill -0 18957'
    git status -sb

Inference PID 18957 runs 112 batches numbered 0–111 with per-batch
cache. A waiting shell starts policy.py and evaluate.py --save after
inference exits. Avoid duplicate writers. Check existing outputs first.
If interrupted, in experiments/71 with no live writer

    export OPENBLAS_NUM_THREADS=1
    python run.py && python policy.py && python evaluate.py --save

Skip existing completed stages. Keep incumbent.json frozen. Verify
all eight simultaneous comparisons and the required extra success.
Report interventions, base harm, oracle and held-out performance.
If few overrides, quantify the per-query opportunity under incumbent
plus to70 separately from the full bank. Document both signs, extend
scripts/check_research.sh, commit and update PR 1. Continue across
phase boundaries. There is no established multi-family scaling gain.
