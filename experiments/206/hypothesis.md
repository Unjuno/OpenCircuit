# Can one head provide the prompt decision?
Development-only screen on cached 201 features and 199 actions.
Fit one logistic classifier per head on its eight standardized
diagonal descriptors (L2 C=1). Select lowest training log loss
per model, ties by lowest head index. Calibrate only the winners
on balanced EM, 201 threshold grid and ties. Require validation
balanced EM above intact and no more than five points of lookup
loss. Also report first-layer winner per model to assess cost.
No evaluation data enter selection. Retain every training loss.
