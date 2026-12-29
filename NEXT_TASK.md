# Phase 47 · Reverse transfer in progress

Check the current writer before starting any inference.

    tail /tmp/log47
    ps -C python -o pid,etime,cmd
    git status -sb

The current launch runs inference followed by python evaluate.py --save.
If interrupted before audit.csv exists and no writer remains, use

    cd experiments/47
    python run.py && python evaluate.py --save

Replay a missing summary from audit.csv with python evaluate.py --save.
Read hypothesis.md, recount, analyze all four references, document
and publish to PR 1. Retire seed 4701 once seen. If oracle pairs do
not increase, choose a new task or intervention. If opportunities
exist, preregister a conditional gate on separate fit, validation and
test tables. Continue the standing objective across checkpoints.
