# Hard transplant
If 303 passes, test base with eight selected heads replaced
at all three target decisions, base unmodified, opposite and
layer-matched random replacements. Use 302 intact Instruct
and equal probability mean. Require selected to gain two
exact hits over every comparator and two hits absent from
the three intact paths. Replay base IDs. Score teacher NLL
separately to distinguish probability gains from EM. No
tuning on unseen templates.
