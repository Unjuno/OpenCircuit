Use phase 70 models, 199 compact calibration rows and the 206
and 207 code and locks. Run python -m unittest, then
OPENBLAS_NUM_THREADS=1 python run.py to refit, python measure.py
for held-out evaluation, and python evaluate.py. Skip run.py
with the committed models. Use evaluate.py --save in a scratch
checkout to regenerate. Resume measure.py with one writer via /tmp.
