# Does the lookup-trained receiver selector transfer to prose?

Out-of-task test with two new Project Gutenberg US titles, Emma
(158) and Wuthering Heights (768). Freeze the phase 56 fit, scores
and margin without using prose labels. Skip 500 lines, normalize
whitespace, use the first 512 unique 16-token prompts per book in
stride-18 windows and their two-token targets. No repeated prompt
within or between these books. Novelty means new evaluation titles,
not absence from donor pretraining. No selection of passages by success.

Require positive simultaneous gains in greedy two-token EM and
reductions in teacher-forced NLL per token vs both intact donors,
mean, self and transfer. Bonferroni 95% for ten contrasts, 20,000
stratified draws of 16 consecutive 32-window blocks per book with
replacement (seed 5801). Also report the two books separately,
action frequencies, damage and the label-aware five-path ceiling.
A failure limits claims about the lookup gate beyond its task.
Check for harm before reusing the method elsewhere.
