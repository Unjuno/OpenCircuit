# Extend a fixed gate without changing its coefficients

[Protocol](hypothesis.md) · [Replay](reproduction.md)

The archived phase 56 decision rule uses native 14m, native 31m,
their mean, self and to31. freeze.py reconstructs it from historical
data only. incumbent.json stores 550 logistic coefficients, scaling
statistics and the selected cutoff. The SHA-256 snapshot must be
unchanged before and after the incremental fit. Both policy.py and
evaluate.py check all 2,048 original phase 56 test decisions.

Each new query has eight phase 70 hits, eight mean NLLs, six pairs
of first-step log top probability and margin and five top-token
disagreement flags relative to to70. The six paths for features use
phase 70 IDs 0,1,4,5,6,7. The incumbent maps IDs 0–4 from phase 56
to 0,1,4,5,6 respectively. A first-batch test replaces the supplied
continuation and checks feature invariance. The new selector can keep
the old action or switch to 7. Its chooser reads only development
labels and saves decisions before final recount.

The first 1,024 query rows fit the incremental predictors, the next
512 validate and the final 2,048 test. Each table has four renderings
in phase 70 order, two questions each. The denominator is 1,024 test
renderings from 256 test table identities. Mean2 is descriptive only.

The repeated historical fit cost about 15.56 million gradient FLOPs
and is not incremental training. At most 120 new coefficients plus
scaling, 4 × 1024 × 5 approximate gradient FLOPs per solver iteration.
Four frozen passes per query, including the extra 32 invariance
examples, about 4.12 TFLOPs for dense projections. The extra donor
is fully executed before the override. No inference savings assumed.
