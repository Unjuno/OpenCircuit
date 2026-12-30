# Direct frozen substitution
Use the same development examples and layers as 177. Replace the
base MLP response with Instruct MLP on the actual normalized base
state. Also reflect the change about the original base output
and silence base MLP as controls. A necessary condition for fitting
an EM selector is one new full match for a fixed replacement beyond
base, instruct and mean. Report overlap with 177 and descriptive
NLL. Same examples, no independent replication claim.
