# Monitor phase 49 and phase 51

    tail /tmp/log49
    tail /tmp/log51
    ps -eo pid,etime,cmd | grep -E 'python (run|policy|evaluate).py|kill -0 13095'
    git status -sb

Phase 49 seed 4901, 56 batches numbered 0–55. A waiting shell runs
policy.py and evaluate.py --save when inference PID 13095 exits.
A second waiting shell launches the entire phase 51 pipeline then
(seed 5101, 84 batches numbered 0–83). Check for completed files or
existing jobs before restarting. Reuse caches and avoid a second writer.
For interrupted stages without a live job, from the relevant folder

    export OPENBLAS_NUM_THREADS=1
    python run.py && python policy.py && python evaluate.py --save

Skip steps already saved. Phase 51 depends on local phase 48 features.
Read the respective hypotheses, recount both, document negative and
positive evidence, extend scripts/check_research.sh, commit and update
PR 1. Require all paired lower bounds positive for either primary rule
and fewer harms for phase 49. If the phase 51 gate fails vs format
selection, compare simpler within-format rules. Continue across PRs.
