# Can fixed response amplification beat a scale-only control?

Replicate phase 77 constrained ranking with seed 8201 and 8202.
Use 256 tables in both orders, two formats and both queries. Compare
fixed self (14m logits plus half the head 13 ablation response)
against each donor, mean logits, frozen gate, 14m logits multiplied
by 1.5 before normalization, and the same response calculation for
neighbor head 12. Require six positive lower bounds on paired complete
accuracy with 20,000 table bootstrap draws seed 8201, 95% Bonferroni.
Otherwise reject the joint claim. Record wins and losses per contrast.
No controller changes, fitting or test-driven choice of scale.
This tests head specificity on a constrained lookup task only.
