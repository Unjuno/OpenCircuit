# New answers coexist with larger oracle losses

Against both donors, 71 self successes were absent from the union
of single-path pair hits. Thirteen were recombinable and 58 required
a missing query answer. Adding mean logits left 55 such successes,
two recombinable and 53 requiring a missing answer. At query level
77 self hits were absent from all three alternatives. Self missed
192 answers available among those alternatives.

The label-aware query oracle solved 442 pairs vs 355 self. Gains of
53 and losses of 140 imply −8.50 points (95% interval −11.62 to
−5.47). The criterion failed. Choosing with answers is an upper bound
for these alternatives. It is not an inference policy. Endpoint
sampling, the prompt candidate prior and chance among three options
limit interpretation. Test a learned override using observable path
confidence, retaining fixed self as a primary baseline.
