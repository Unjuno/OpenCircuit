Both attention rankings missed the top two single-head benefits.
For 31M the matched winner reduced NLL to 1.487 vs 1.715 selected,
but 70M favored attention (1.639 vs 1.797). Neither redundancy
flag fired. Weak negative interactions, uneven slot difficulty
and token weighting may separate margins from full EM. Both
halves selected the same margin pairs. Test greedy behavior.
100,921,344 frozen slots, no optimizer. 25 shared prefix and 33
teacher positions and readouts per donor and prompt. Across
128 queries about 0.676 dense TFLOP using 268 conventions.
