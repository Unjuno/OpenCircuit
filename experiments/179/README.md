# Post-execution disagreement prediction
See hypothesis.md for the frozen selection rule. The ridge target
is positive-path token correctness minus base token correctness.
Only disagreements enter the fit. The calibration mean residual
correction replaces the intercept by mean calibration target minus
mean fitted linear term. Ten slopes plus one intercept. No labels
enter gate(). Outputs include all candidates even on abstention.
All methods use causal reference prefixes and no free generation.
The first greedy miss makes later token matches irrelevant to EM.
The gate needs both donors and a masked Instruct pass, so no
inference saving is implied. 269030016 frozen parameter slots.
Across 672 items at length nine, three full passes per item with
three last projections, about 4.195 dense TFLOP excluding attention
products and normalizations. Ridge normal equations cost roughly
220 FLOP per training disagreement plus a 10 by 10 solve, excluding
feature extraction, calibration and scaling.
