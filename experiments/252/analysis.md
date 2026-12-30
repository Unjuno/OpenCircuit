Joint reached 10/128 vs 12 for both base and mean. Two exclusive
rescues offset two losses vs Instruct. Joint minus mean was -1.56
points (99% paired percentile interval -7.81 to +4.69). First
digits gained seven, incorrect copies fell by 18 and correct
inventories gained only one. A different demo, longer continuation
and changed query composition all confound a length effect.
The single and random controls produced 10 and 9. No superiority.
Close these sets. Small discordant counts limit bootstrap precision.

269,030,016 frozen parameter slots. No updates. Per query two
prefills averaging 46 tokens each, seven runs of 11 decode steps
and 79 vocabulary projections total. Dense estimate 5.17 TFLOP
across 128 queries using 251 conventions. Timings include shared
prefixes, loading and concurrent CPU work.
