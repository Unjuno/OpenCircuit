# Independent-family rescue opportunities
Each row of smol.csv holds six target and six greedy tokens.
The JSON dictionaries record only observed continuations for
offline string-level replay. No whitespace normalization or
special-token stripping. Reference strings are checked against
the shared table generator. Rates condition on SmolLM2 misses
or hits. Oracle rows use labels and have no deployment meaning.

SmolLM2-135M uses 134,515,008 frozen parameters. The
58-position prefill and five decode steps cost approximately
26.34 dense TFLOP across all 1920 queries including six vocabulary
projections per query. This excludes attention score products,
softmax and the already recorded cost of Pythia in 217. The
families differ in size, vocabulary and training. The comparison
does not isolate an architectural cause.
