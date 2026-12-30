# Frozen list selector on unseen triples
All non-demonstration, non-training unordered digit triples are
used once per operation. Ordering is randomized once per triple.
CSV structure follows 245. Decoding dictionaries contain only
observed sequences. Exact comparison preserves spaces and special
tokens. Both selectors reuse three complete nine-token greedy
continuations. No reference labels enter routing. The test checks
that the rule is syntactically identical to that frozen in 247.
