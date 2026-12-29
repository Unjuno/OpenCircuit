# Exploratory milestone 11

One Pythia 14m/31m pair. Test whether native final-layer descriptors predict
when translated final MLP or attention updates (alone or jointly) rescue
greedy two-token exact continuation over mean logits. Primary success requires
strict EM gains over both donors and mean logits on Alice, at least one
exclusive rescue and positive paired lower bounds against all three
(Bonferroni 95% family, contiguous batches as clusters). Otherwise the
milestone criterion fails. Internal information must also beat output-only
to warrant follow-up attribution. Check synergy against summed single effects.
Alternative explanations include output confidence, extra decoding paths and
book-specific patterns. Freeze choices before Alice scoring. No model-family
generalization claim.
