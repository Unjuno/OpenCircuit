Use phase 39 dependencies, donor files and tracked choices. Run here.

    python -m unittest
    python run.py
    python verify.py --save

To recount without models run python verify.py. No fitting. One CPU
batch of 30 queries for each donor costs about 8.69 GFLOPs in dense
projections. Outputs contain only intervals and row indices.
