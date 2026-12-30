# Joint internal perturbation versus logit addition
Choose the two lowest mean transfer NLL heads in the 156 training
cache on phase 150 (distinct layers, ties by index). At each last
position compare half the 14M logit effect of removing both heads
simultaneously to the sum of half-scale single effects on 70M.
Use .17 per twelfth of 134 works with exclusion checks. Require
positive lower bounds vs additive, both singles, intact donors,
equal mixture and 154 intact learned blend for NLL. Test EM as a
separate family requiring the same plus one novel full hit.
Bonferroni family 95%, 20000 draws of 24 books, seed 17001.
Log centered interaction RMS under reference prefixes separately.
