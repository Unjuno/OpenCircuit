# SmolLM2 attention retrieval descriptors
Each prompt has four six-token records and a two-token repeated
key plus colon. The final three stored IDs are targets. Attention
is read only for the first 26 positions. Each descriptor row
holds 270 contrasts per model, layer-major. Contrast depends on
record boundaries and token equality, without a semantic role
assignment. This builds on phase 82 lookup with four records and
a different action-selection method.
