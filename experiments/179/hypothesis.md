# Can intervention effects identify rescues?
Freeze layer 14 from 177. Predict plus versus base top-token gain
on disagreements by ridge with standardized slopes and penalty 20.
Use logit gaps and entropy for base, instruct and plus, votes by
instruct and mean for each competing token. Features are post full
donor execution. Train on 177. Calibrate by subtracting average
prediction error on first eight 167 works at .63 under SmolLM2.
Validate on remaining eight at same offset. Choose never, positive
calibrated gain or always by maximum three-token EM, then minimum
NLL, ties in listed order. On agreement keep base for gated policy.
Test once on 134 works at .63 under SmolLM2. Require gate selected,
one full hit beyond all controls, and positive adjusted lower EM
bounds over base, Instruct, equal mean, always plus and always minus.
Paired 20000 book draws, seed 17901, Bonferroni across five. Report
gated candidate regardless of selection. NLL secondary. Development
books and test books recur in other studies.
