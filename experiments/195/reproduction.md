Stage phase 70 local checkpoints and retain upstream locks and caches.
Use python -m unittest before inference, then python run.py and
python evaluate.py. Use evaluate.py --save in a scratch checkout to
regenerate. Run within the experiment directory, one writer at a
time to resume cached batches under /tmp. Phase 197 checks 196 outputs.
