GPT-2 scored five pairs, its student zero and averaging one.
The entire family solved the same five cases, one beyond the
322 bank. This failed the two-case criterion. Capital accuracy
15 vs one, code hits eight vs zero. Student collapse, code
frequency and tokenization offer plausible alternatives to
a circuit-level explanation. The longest target used seven
tokens. No holdout prompts. See 329 for cache checks.

Two frozen models, 206,352,384 resident slots and zero updates.
Shared prefix 1009 positions per model, 1728 decode/readouts
per model. About 0.96 dense TFLOP using 12*d^2 per layer
plus d*vocabulary per readout, counting two FLOPs per MAC.
First attempt aborted on tuple cache crop after 243 prefix
positions per model and 108 GPT-2 readouts (about 0.089 extra
TFLOP, timing unavailable). No failed generations scored.
The retry explicitly threads returned caches and checks length.
