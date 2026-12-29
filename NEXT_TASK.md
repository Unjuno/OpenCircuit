# Continue cross-family replication

    tail /tmp/log85
    ps -eo pid,etime,cmd | grep -E 'python (run|evaluate).py|kill -0 23046'
    git status -sb

Phase 85 PID 23046 runs batches 0–31. A waiting shell automatically
runs evaluate.py --save. Never start a duplicate writer. If interrupted
and no active writer remains, in experiments/85 resume with

    python run.py && python evaluate.py --save

Skip inference if environment.json exists. Verify with python -m
unittest and python evaluate.py. Read hypothesis.md, report paired
changes, simultaneous bounds and costs. Commit analysis and extend
scripts/check_research.sh, bilingual records and PR 1. Earlier checks
through phase 83 passed, 84 passed individually.

Next compare unrestricted and prompt-constrained ranking on the same
fresh Pythia prompts. Freeze the response and use independent tables.
If SmolLM2 fails, check whether deletion sensitivity predicts the
sign of amplification before expanding the search. Do not tune on
8501. No established cross-family scaling gain.
