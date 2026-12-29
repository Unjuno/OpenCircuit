# Phase 59 · Check four-title replication

    tail /tmp/log59
    ps -eo pid,etime,cmd | grep -E 'python (run|evaluate).py|kill -0 15553'
    git status -sb

Single writer PID 15553 started 128 batches 0–127. A separate shell
waits to run python evaluate.py --save. Check completed files before
restarting. In experiments/59 if interrupted without a writer use

    python run.py && python evaluate.py --save

Skip inference when audit.csv and environment.json exist. Recount from
published rows with python evaluate.py. Read hypothesis.md. Require
all four adjusted EM lower bounds positive and NLL reduction against
14m above −0.01 at the lower bound. Document title-level effects,
retire all four books, update scripts/check_research.sh and PR 1.
If no replication, isolate repeated-context effects from generic
language modeling. Keep the overarching goal active.
