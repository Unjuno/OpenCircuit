# Low-cost conditional decoding
Probe unscaled 14M at token twelve. Fit two ridge event scores
using phase 293 outcomes and the 296 kernel. The scaled small
path runs only when predicted rescue exceeds predicted harm,
otherwise the larger scaled pair runs. Chosen execution repeats
the required prompt prefill. No labels or target IDs enter test
inference. The archived cross matrix enables verification of
scores without checkpoints. Chosen IDs are checked against
independent generation for each arm from 293, in its original
order. This panel uses a disjoint 32-word vocabulary. See hypothesis.md for the single primary comparison.
Diagnostic intervals resample prompts. The cost estimate includes
dense matrix multiplies and the probe, excluding attention
products, elementwise work, model loading and counterfactuals.
