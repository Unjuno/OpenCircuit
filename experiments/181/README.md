# Locked layer 2 reflection
Use the two frozen 135M SmolLM2 models, with 269030016 parameter
slots. Layer index 2 is zero-based. See 178 for hook semantics.
No gradient training. Selection reused 178. Four passes and two
extra MLP calls per nine-token sequence, three output projections
per pass. About 1.616 dense TFLOP across 192 items excluding
attention products and normalizations. No free decoding. The CSV
gain is control minus reflected mean NLL per token.
