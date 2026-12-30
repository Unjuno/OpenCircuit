# Later decisions
Keep 251 first digit fixed. For training triples only, estimate
independent gradients for digits two and three with correct
teacher prefixes, one backward per position. Select eight signed
heads per position as in 251. Greedily test first only, first plus
second, first plus third, all three, and first plus matched random
later actions. Require all to beat first and random by two EM
each, plus two exclusive answers vs 245 donors and mean.
Report oracle ceiling for routing. Reserve 145 unused quadruples.
