# Token-level book sensitivity
Refit 48 simplex pools (16 books by three types) using 540 tokens
per fit, two or seven parameters per pool. 900 constrained iterations
in the recorded run. Each gradient requires two matrix-vector products
of 540 rows. No new donor passes. Cache processing time excludes
imports. The target-dependent stratification is descriptive only.
The book bootstrap ignores dependence among fitted folds.
