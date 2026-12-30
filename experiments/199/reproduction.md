Use phase 70 models. Run python -m unittest then, for each of
train, cal and val, run python run.py SPLIT and python pack.py SPLIT.
Run python evaluate.py. Use --save for regeneration in a scratch
checkout. The raw local CSV is ignored. Compact seven-digit copies
are versioned. Use one writer per split to resume /tmp caches.
