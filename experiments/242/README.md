# Crossed cache and token pathways
screen.csv stores one generated space followed by two triples
for intact and joint caches. Each triple contains the generated
tens ID and the units predictions when feeding intact and joint
tens respectively. The cache here contains keys and values from
processing the space token, which produced the tens prediction.
The units step is always native. Prompt history is shared. No
gold tens IDs enter the forward passes. Evaluation requires
exact agreement with 239 for both natural continuations and
invariance to which source supplies an identical tens ID.
Bootstrap intervals resample both axes, preserving carry strata.
Only the two hybrid comparisons vs intact are primary.
