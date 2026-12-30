# Leave-one-book-out sensitivity
For each omitted title use 540 target tokens in the other 15 titles.
Fit seven coefficients twice per fold using phases 184 and 186
algorithms. No new model runs. Finite fits take approximately 48.4
million elementary operations total, plus the constrained iterations
in results.csv using 540 by 7 matrix products. Timing excludes imports.
Total variation is half the coefficient L1 change from the full fit.
Bootstrap intervals resample the fixed fold differences, ignoring
their dependence. Treat them only as descriptive.
