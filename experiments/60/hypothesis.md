# Is the head response useful when a two-token suffix recurs?

Use four new Gutenberg titles 160,730,766,134. In each, find the
first 64 disjoint 32-token prompts whose final bigram has an earlier
occurrence fully before that suffix, leaving two earlier continuation
tokens. Pair with the first following disjoint prompt without such
a recurrence. Skip 500 lines, strip end matter, collapse whitespace.
Advance one token at a time until a prompt qualifies. Require unique
prompts throughout. Reserve two target tokens after each selected
prompt. No test of the actual continuation enters sampling or routing.

Use phase 59 actions. Primary outcome is mean NLL reduction per token
for self amplification versus 14m. Require positive simultaneous
lower bounds for the effect on repeat prompts, the difference of
that effect between repeat and following control, and the improvement
over head 14 on repeat prompts. Stratify by book and resample blocks
of eight consecutive matched pairs, 20,000 draws, seed 6001 and
Bonferroni 95% for three contrasts. Report EM and cross-model references
descriptively. This tests context-conditioned response, not causal
identification of repetition or population prevalence. Two books
share an author. All four are unseen titles in this project.
