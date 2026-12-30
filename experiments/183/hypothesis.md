# Cross-family response at shared token boundaries
Development only, 177 contexts. Transfer half the change in normalized
log probability from Pythia 14M head 13 to SmolLM2 base at matching
ByteLevel token strings. No effect on unmatched recipient logits.
Re-encode each observed prefix separately. Abstain on non-roundtrip
prefixes. Compare base, projected donor (unmapped mass distributed
as base), equal probability mixture, sign reversal and head 12.
Require at least one hit missed by all controls and positive lower
bounds for EM and NLL gains against all five controls, Bonferroni
over ten book bootstrap contrasts, 20000 draws seed 18301.
This tests a vocabulary connector, not native donor generation.
Mask only the final observed donor position in each right-padded row.
