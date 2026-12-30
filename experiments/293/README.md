# Continuing a repeated word pair
Each prompt contains ten distinct tokens and a repeated bigram.
Gold is the following four tokens in the initial sequence.
CSV holds twelve prompt IDs then four targets. Output blocks
are four IDs per arm in results order. Pair averages 31M and
70M probabilities, triple includes 14M. Each rollout is greedy
on its own prefix, unrestricted vocabulary. Only offset zero
starts a literal repeat of the full sequence.
