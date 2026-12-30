# Temperature sensitivity

Run python -m unittest, python run.py and python evaluate.py here
after 145. Recount recomputes both locks. To regenerate in a copy
without JSON locks use python fit.py and python fine.py. The
coarse and fine grids fit eight scalars each on 48 validation
questions from 136. Each sweep evaluates 48 × 5 × 8 scores per
temperature. No new model calls or gradient updates.
