# Cache correctness across paths
Check the first row of every prompt length in 328 and every
action. Replay the generated tokens using one teacher-forced
uncached full forward per donor and reconstruct each decision
including dynamic switching from the previously generated
comma only. Require exact agreement on every checked token.
No reference answer used. No new panel. Invalidate 328 on mismatch.
