Use the phase 27 CPU environment and checkpoints. From this directory
run python -m unittest, python run.py train, python run.py screen,
then python evaluate.py. The last command alone checks archived runs
without weights. Use --save in scratch to regenerate decoded outputs
and metrics. One writer can resume cached batches under /tmp.
