# Does magnitude ranking transfer to unseen head pairs?

On two fresh titles, Gulliver's Travels and Woman and the Republic,
take 256 phase 58 windows each. Rotate the within-layer indices of
both phase 62 heads by one, two and three modulo four. This yields
three disjoint pairs (8,1), (9,2), (10,3), still crossing layers
zero and two. Keep the same interpolation, deletion and scale.
No fitting. Predict the absolute first-token interaction rank by
absolute partition shift before joint execution. Within each book
and pair compare Spearman correlation to a null permuting contiguous
16-window blocks of predictions, 10,000 permutations, seed 6501.
Require positive correlations and one-sided Monte Carlo p below
0.05/6 on all six contrasts. This tests rank generalization only.
Report signed correlations, zero and forecast MSE, joint and anchor
EM descriptively. Block exchangeability is an approximation.
