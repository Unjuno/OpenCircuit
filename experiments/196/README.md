# Greedy query interventions
The generator receives only prompt tokens. Generate the first
two tokens once and branch for the third. Target tokens join the
cache after generation. Six 14M passes per prompt at lengths
36,37 and four times 38. 4320 actual output decisions including
shared prefixes. Approx 0.438 dense TFLOP. 14067712 frozen slots
and no training. A startup tokenizer unpacking error was corrected
before scoring. Both tokenizers still check boundaries.
