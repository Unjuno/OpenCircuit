Use 211 data, its frozen A and the 212 modules. From here run

    python -m unittest
    OPENBLAS_NUM_THREADS=1 python refit.py
    python run.py
    python evaluate.py

Only regenerate reports with evaluate.py --save in scratch.
