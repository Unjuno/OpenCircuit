# Prompt-state rescue and harm prediction
Use 293 only. On the intact prompt at token twelve, concatenate
the three normalized donor final hidden vectors. Fit ridge
on the linear Gram matrix with penalty 0.3, centered targets,
separate binary rescue and harm labels for switching scaled
pair to scaled 14M. Clip scores to [0,1]. Switch only if rescue
exceeds harm. No target, generated token or scaled action enters
features. Ten contiguous folds of twenty distinct cycles,
balanced by offset. Compare offset-only training event rates,
static arms and scaled triple. Require three net hits above
each non-oracle comparator, positive paired 95% bootstrap lower
bound vs scaled pair and both AUCs above .55. Report AP and Brier.
