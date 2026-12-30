# Bounds on switching
Use the exact reference prefixes from 175. A label oracle may select
the better path once per item or switch per token. The latter can
match a continuation only if each target token is top one on some
path. For NLL minimize over the same two options at each granularity.
These are separate bounds with different decisions. Neither can
be implemented at inference. Token rescue and harm rankings use
reference prefixes, including those unreachable after greedy errors.
