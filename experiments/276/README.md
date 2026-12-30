# Head scaling and output combination
Use phase 268 IDs and phase 275 margin-selected heads. generated.csv contains
three tokens per arm, in results.csv order. Each arm decodes
its own prefix. Reuse 25 unmodified prefill positions, then
scale the attention output before its dense projection during
each of three decisions. Halved and random arms average both
models. Exclusive hits exclude the two originals and their mean.
