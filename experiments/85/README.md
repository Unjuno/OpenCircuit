# SmolLM2 within-model replication

See [protocol](hypothesis.md). Use phase 43 environment and licensed
local base model and phase 11 Pythia tokenizer. From here run python
-m unittest, python run.py and python evaluate.py --save. Restart
one writer to resume. Use python evaluate.py for a tracked recount.
The phase 82 generator supplies only synthetic strings. Verify each
SmolLM2 tokenization round trip and both model checksums. No
Pythia inference. The two endpoints share the same candidate list.
Mask the three prediction positions at layer 18 before output
projection, including all downstream effects. Both response paths
share the unmodified forward pass. No additional training.

Full run uses 512 queries × three candidates × three model calls.
For width 576, KV width 192, gated MLP width 1536, 30 layers,
22 input positions and three projected positions, the dense plus
attention estimate is 22.463 TFLOPs including vocabulary projection.
Actual runtime depends on CPU sharing. No weights included.
