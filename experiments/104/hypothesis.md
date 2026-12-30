# Can a base head improve a second donor on ordinary prose?

Use the eight phase 98 books and 16 fixed 23-token spans per book
with starts linearly spaced from 5% to 9% of body token length.
These early sections may include front matter. Use frozen SmolLM2
base and Instruct. Transfer half the base head 168 deletion response
to Instruct over all three prediction positions. Require positive
adjusted lower bounds on mean token log probability vs both donors,
mean logits, equal probability mixture, base self amplification
and analogous adjacent head transfer. Bootstrap eight books 20,000
times seed 10401, Bonferroni 95% over six comparisons. Record
greedy exact suffix matches. No learning, cue construction or
threshold. Shared ancestry limits independence.
