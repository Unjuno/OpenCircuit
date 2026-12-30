# Bidirectional multi-head intervention
Host 0 is SmolLM2-135M, host 1 its Instruct derivative. At each
of two digit decisions replace host attention output after o_proj
by the equal mean of both networks' attention outputs. This changes
the attention contribution to the residual stream before the MLP.
Other layers and prefill remain native. Both branches condition
on the same generated tokens for each action. The intervention
does not assume independent pretraining. Unlike the earlier
phase 27 exchange, this screen operates on intermediate attention
outputs with generated arithmetic answers.

actions.csv starts with three reference IDs. It continues with
three greedy IDs per arm in arms.names order. Probability averaging
is applied at each decision. The permuted arms rearrange the
donor residual coordinates identically on both digit steps.
Cost for 96 training rows is about 3.41 dense TFLOP. Per prompt
the shared prefills use 102 positions, two independent donors
use four decode positions, the mixture uses four, and twelve
branches use 48, with 34 total vocabulary projections. Full
donor forwards run even after reading the target layer. The
269,030,016 parameter slots count both related checkpoints once
each, without deduplicating coincident values. No updates.
