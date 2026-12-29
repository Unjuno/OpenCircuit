# Transfer a lookup-trained policy to natural continuation

[Protocol](hypothesis.md) · [Replay](reproduction.md)

Use independent titles and fixed windows, without training on prose.
Fit once again on phase 56 data and require identical validation cutoff
and all 2,048 lookup decisions. The frozen policy uses the first-step
top probability and log margin of all five actions. No label routing.
Record binary two-token exact hits, ten features and five NLLs. The
first-token feature check replaces the supplied continuation on batch
zero. The second-token prediction uses the reference prefix for NLL
and exact match only. Report per-token perplexity as exp(mean NLL).
Each book contributes equally to the stratified bootstrap, with
contiguous 32-window blocks to reduce the independence assumption.

Two intact passes and one masked pass on 1,024 windows plus a check
of 32, about 362.92 GFLOPs in dense projections. No donor updates,
no prose fitting, 550 repeated logistic coefficients and about 15.56
million gradient FLOPs to reconstruct the phase 56 policy.
