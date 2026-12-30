A pair scored 26.32% vs 25.69% A mask (gain 0.625 points,
adjusted interval −0.24 to 1.49) and 24.03% intact (gain 2.29,
0.94 to 3.58). It failed against parser mask and the lower lookup
bound of −5.42 points breached the −5 margin. Parser pair led at
28.09%. The joint operation solved 39 crossed examples missed by
intact and both singles, yet aggregate interaction was −27 hits.
Neither positive synergy nor cross-family superiority follows.

Imperfect key detection, the cost of misrouting lookup and overlap
between branches all limit gains. Move to the stronger SmolLM2
host and test whether there is meaningful independent headroom.
No training. Same 84,494,336 frozen slots as 211, with two extra
38-position passes per query, about 1.18 dense TFLOP total.
No label-dependent selection on these 480 tables.
