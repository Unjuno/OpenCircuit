# Temperature-only output control
Use checkpoints from phase 70 and books from 150, 165 and 167.
Run here.

    python -m unittest
    python run.py 150
    python fit.py
    python run.py 165
    python run.py 167
    python evaluate.py --save
    python evaluate.py

Skip fit.py with the stored choice. Recount checks refit and unit
temperature agreement. Resume with one writer per split. Training
uses 13 mixture weights, 200 EM steps over 576 tokens, approximately
6 million elementary operations. No updates to the three donors.
The 13 alternatives are rescaled outputs from three intact passes
per prefix. Total across 672 prompts is about 0.981 dense matrix
TFLOPs excluding vocabulary normalizations, no free generation.
Equal parameter count refers only to the fitted mixture weights.
