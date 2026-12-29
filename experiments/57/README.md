# Raw confidence controls

[Design](hypothesis.md) · [Replay](reproduction.md)

Top5 and gap5 use all five actions. Top2 and gap2 use only self and
transfer. Top refers to first-token log probability, gap to the first
two log probabilities in descending rank subtracted from each other.
Only the choice stage differs. The counts are paired table successes.
The last four columns of results.csv concern crossed formats alone.
Rescues and harms describe moving from each simple rule to the gate.
