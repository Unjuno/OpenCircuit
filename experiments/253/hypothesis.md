# Can pre-intervention states choose between frozen actions?
Training-only diagnostic. Compare unconditional joint against
routing between intact, joint and matched random from 251.
Predict rescue and harm relative to intact separately using
kernel ridge regression on the normalized final prompt state
before any generated token. Fix linear kernel and ridge 0.1,
center outcomes on training rows. Choose highest predicted net
gain, default intact at nonpositive scores. Hold out groups
of eight triples with both operations together. Compare a
task-only mean selector and post hoc oracle. Require two EM
gains over joint and task-only and positive net over intact.
The action library used all training triples. No independent
inference from cross-fitting. Do not read 252 outcomes.
