# Delayed deletion on the phase 51 book

[Decision](hypothesis.md) · [Replay](reproduction.md)

The two-score gate sees 14m log confidence and top-two margin only.
Eight scores add 31m and two native mixtures. Ten add the candidate
response. All action probabilities use the phase 50 mixed fit labels.
All gates can output 14m, 31m, mean or transfer. Score inputs are sliced
before standardization. The ten-score choices must match phase 51.

The counterfactual execution count assumes one batched length-18
evaluation per required donor and query with two output projections.
This is a teacher-forced equivalent work estimate. Cached autoregressive
timings, batching losses and attention products are not included.
The ten-score policy needs a masked pass on every query. Both narrower
policies need it only for chosen transfer. These are saved logical calls.
No actual donor inference or changes here.
