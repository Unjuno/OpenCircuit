# Can prompt states predict when to abstain?
Exploratory cross-fitting on 239. Hold out two demonstration
blocks and eight operands per fold, train on the disjoint
8 by 24 rectangle. Use block modulo 5 and operand modulo 4.
Fit standardized ridge regression with alpha 100 to signed hit
change. Take action for strictly positive estimates, abstain on
ties. Primary features are 239 pre-action features. Compare
confidence only, four operand digits only, always and never.
Advance only for strict net gain against all controls and a
positive targeting component within operands relative to matched
random assignment. The original action used training operands.
No independent confirmation or inference from pooled fold CIs.
