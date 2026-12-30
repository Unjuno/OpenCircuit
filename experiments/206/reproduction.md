Use 199 compact splits. Recount with python -m unittest and
python evaluate.py. To refit, regenerate 201 raw features first
and run OPENBLAS_NUM_THREADS=1 python run.py followed by
python evaluate.py --save in a scratch checkout.
