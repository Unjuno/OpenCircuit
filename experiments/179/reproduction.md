Stage phase 27 models, phase 150, 167 and 134 books and phase 177
training cache. Run in this directory.

    python -m unittest
    python audit.py
    python run.py train
    python run.py calval
    python fit.py
    python run.py test
    python evaluate.py

Skip fit.py with committed lock. Recount verifies selection and
phase 177 train replay. Use evaluate.py --save for regeneration
in a scratch copy. One writer per split can resume from /tmp.
