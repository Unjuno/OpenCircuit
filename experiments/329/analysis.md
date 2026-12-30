All 180 checked token choices agreed. This covers three rows
and every arm, not every country or equality of all logits.
Teacher forcing uses model generations only. The initial attempt
stopped before inference because sources.json was resolved from
the caller. The helper now resolves it relative to its module.
Two frozen networks, zero updates. Each processes 600 positions
and 180 readouts. Approximately 0.18 dense TFLOP under 328
assumptions. Fingerprints verified before and after.
