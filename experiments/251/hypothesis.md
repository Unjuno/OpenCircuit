# First-element intervention
Pool 96 training prompts from 245. On Instruct, differentiate
second-token NLL after the generated opening bracket. Choose the
top eight absolute mean head gradients over all prompts and adjust
each multiplier by 0.25 downhill. Only intervene for token two.
Compare intact, strongest single, opposite and random eight (25101)
as in 235, plus frozen 245 base and probability mixture. Require
two more complete hits than each comparator, one hit beyond both
donors and mixture and fewer incorrect input copies vs intact.
Report syntax, digit inventory and first-element errors. Treat
this as training selection. Reserve four-element lists.
