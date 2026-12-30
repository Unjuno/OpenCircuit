# Independent family diagnostic
Reuse 217 pair_test only. Compare strict decoded six-token SmolLM2
EM with three-token Pythia 14M intact, suppressed, inverted, paired
and locked A pair. Report rescues and losses, table-balanced EM and
paired table bootstrap intervals (20000, 21801, descriptive 95%).
Report separate label-based ceilings. Require at least 48 examples
rescued by locked A pair (2.5% raw opportunity) before investing
in cross-family routing. Otherwise prioritize SmolLM2 interventions
on harder disjoint training prompts. No confirmatory inference.
