# Does removing a premature row delimiter restore correct retrieval?

Use 128 fresh modifier-last tables (8101 and 8102), two formats and
both queries. For all paths and the frozen selector, forbid only the
format-specific row terminator at step three. Compare complete paired
hits of masked gate against unmasked gate, masked donors and masked
mean logits. Require four positive simultaneous lower bounds using
20,000 paired table draws, seed 8101, 95% Bonferroni. Separately
report rescue fraction among gate queries ending early after a
correct prefix. No label-driven switch. All methods know value
length and the format. Score exact matches with causal reference
conditioning, mathematically equivalent to greedy exact match for
fixed paths. The first step uses unrestricted logits. No training.
