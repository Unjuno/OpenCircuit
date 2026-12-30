# SmolLM2 action diversity
Development only, 16 phase 150 books retokenized at .92 per twelfth,
7 prompt and 3 target tokens. Silence Instruct MLP output across
positions for layers 2,8,14,20,26 separately. Add half intact minus
masked logits to base. Compare intact paths, equal probability mean,
reversed shift and masked Instruct. Require at least one full hit
from a fixed positive action missed by all three intact controls
before fitting EM gates. Also measure hits beyond all controls,
per-token oracle and NLL. Descriptive bootstrap over books,
no confirmatory inference. No evaluation books used.
