# Fresh table replication
On 480 newly drawn tables generate three answers each, with the
same day and three different query months. The first two tokens
are shared across methods for a given query. Branch on token
three and separately score the correct day and separator prefix
for each method. Compare to the average over six assignments
as in 197. Count free outputs separately from forced evaluations.
No training. 14067712 frozen parameters. Ten passes per item,
8640 greedy output decisions plus 5760 forced evaluations.
Approximately 1.466 dense TFLOP including projections, excluding
attention products. Timer and model fingerprint in test_environment.json.
