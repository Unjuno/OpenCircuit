# Infinitesimal projection transplant
On 302 exploration only, freeze SmolLM2 base host and Instruct
donor. Introduce a shared gate per head interpolating its query
rows and output columns from host to donor during the three
target decisions. Use the unmodified prompt cache before those
decisions. At zero differentiate summed teacher-forced NLL.
Rank by most negative pooled derivative. Require at least eight
negative heads and a central difference check on a fixed subset
before evaluating the first eight as hard transfers. Freeze
also eight opposite and layer-matched random controls, seed 303.
Report derivative stability by separator and target cycle.
No line search or tuning on validation prompts.
