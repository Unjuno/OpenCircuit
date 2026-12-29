# Continue the active goal

    tail /tmp/log79
    tail /tmp/log82
    ps -eo pid,etime,cmd | grep -E 'python (run|evaluate).py|kill -0 21503'
    git status -sb

79 PID 21359 and 82 PID 21503 each run batches 0–63. Each has
an automatic evaluate.py --save step. Never start a second writer.
If interrupted with no live process and incomplete inference, from
the corresponding experiment directory resume via

    python run.py && python evaluate.py --save

If environment.json exists and only summary.json is missing, just run
python evaluate.py --save. Verify each with python -m unittest and
python evaluate.py. Read hypothesis.md before interpreting results.
Report all wins, losses, simultaneous bounds, costs and limitations.
Append both recounts to scripts/check_research.sh and update English
and Japanese records, commit separately and sync PR 1 without force.

If fixed amplification fails specificity, test whether observed
ranking changes are explained by unconditional row-position priors
using matched permutations on fresh tables. If supported, replicate
across a different public family before scaling. Keep independent
model selection and test splits. The standing objective stays active.

Phase 83 complete. Phase 84 is queued after 79 inference and will
evaluate automatically. Inspect tail /tmp/log84 and process status
before resuming. There are 36 batches numbered 0–35. Apply the
same single-writer, recount and documentation steps above.
