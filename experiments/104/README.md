# Base-to-Instruct response transfer on prose

Use phase 94 text downloads and both local phase 27 donor folders.
Run python -m unittest, python run.py and python evaluate.py --save.
Recount via python evaluate.py. Restart one writer to resume. Each
path records three log probabilities and a greedy suffix hit. Raw
text, no chat template. Head response includes downstream layers.
Four calls per input (base, Instruct and two base ablations) give
2.496 matrix TFLOPs at length 22 with three projected positions.
269,030,016 parameter slots across related models. Zero training.
