# Improvement over separator alone, inconclusive over learned alternatives

Margins 0, 0.02 and 0.05 tied at 81/256 validation pairs. Fewer
overrides selected 0.05. The fixed diagnostic is therefore identical.
On 256 fresh tables × four formats, 383 of 2048 query decisions changed.
The hybrid scored 393 vs separator 372 (36 rescues, 15 harms, +0.10 to
+4.10 percentage points after adjustment). It scored 75 pairs missed
by both raw donors and mean. Its gain over mean 263 was +8.69 to +16.89
points. The original router scored 388 and restricted router 367.
Both corresponding intervals included zero, failing the registered rule.

The narrow lower bound vs separator is sensitive to sampling. The
original router itself moved from below to above separator across seeds.
The same vocabulary, heads and format grid were reused and the margin
was selected on previously used validation data. Replicate frozen choices
on new vocabulary. Compare to a learned formatting-only control, since
differences in punctuation sensitivity could explain some gains.
