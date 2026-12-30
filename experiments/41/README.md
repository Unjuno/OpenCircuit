# Prospective test of transfer beyond logit interpolation

[Decision rule](hypothesis.md) · [Replication](reproduction.md)

Reuse phases 39 and 40. The generator checks both new chunks against
each other, the earlier generator seeds and phase 39 before any scoring.
Phase 39 choices never enter training. Its cutoffs are checked in
verify.py including the matched control. Each phase uses the same
pseudorandom bootstrap indices for an independent bank of tables.
These are independent draws of prompts with shared words and models.

The routing CSV schema, frozen models, fit and costs match phase 39.
summary.json retains the original seven-contrast decision. oracle.json
records the primary phase 41 criterion, selected table indices and
impossibility counts as lists. Bounds are computed on selected queries
only with phase 40 tolerance. Raw and mixed finite predictions are
checked after rebatching. Each oracle table adds about 0.579 GFLOPs.
This diagnostic uses labels after the choices have been saved.
