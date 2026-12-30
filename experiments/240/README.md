# Cross-fitted signed benefit

scores.csv columns are state, confidence, digits. State uses
margin and entropy plus a 32-coordinate projection. Confidence
drops the projection. Digit features contain input operands only.
Targeting subtracts the expected uniform allocation at the same
intervention rate for each operand. Summary pairs are ROC AUC
and average precision for the score (rescue) or negation (harm).
