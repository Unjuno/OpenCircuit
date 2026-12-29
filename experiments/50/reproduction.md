Use phase 48 arrays and adjacent code. In this directory run

    OPENBLAS_NUM_THREADS=1 python run.py
    python evaluate.py --save

Use python evaluate.py for the tracked recount. No additional donor
work. Eight fits of 550 coefficients each including bootstrap copies.
5,439 solver iterations correspond to about 111.39 million gradient
FLOPs. Development labels are reused across folds.
