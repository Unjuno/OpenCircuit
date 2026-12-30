# Select for joint benefit
On 150 prompts evaluate ten pairs of 14M heads 1,6,13,18,23.
For each pair subtract mean joint NLL from the lowest mean NLL
among additive, both singles and recipient 70M. Choose maximum
even if negative, lexicographic ties. Report centered interaction
RMS separately and its rank association with score benefit.
A nonpositive maximum fails the training screen. No test claim.
Freeze selection for comparison on fresh positions.
