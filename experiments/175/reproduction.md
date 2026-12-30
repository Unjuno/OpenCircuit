Stage the phase 70 models and books from 150, 167 and 134.
Run here with one writer per split. Interrupted jobs reuse /tmp batches.

    python -m unittest
    python run.py train
    python run.py dev
    python fit.py
    python run.py test
    python evaluate.py

Use the committed lock for exact replay. Refit in a scratch checkout.
Use evaluate.py --save to regenerate reports there.
