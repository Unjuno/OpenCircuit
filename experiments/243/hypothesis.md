# Key versus value mediation
On all 320 crossed training prompts use the intact greedy tens
token. Save all layers' keys and values for the generated space
position under both 235 schedules. Cross those tensors in the
cache before decoding units. Require exact replay of intact
and cache-only outputs. Primary diagnostic is how often each
single replacement reproduces the full cache change when the
tens token agrees and units differ in 242. Call one component
dominant only if it reproduces at least 75% and exceeds the
other by 25 percentage points. Report extra changes outside
that subset, exact hits and interaction. This is mechanism
analysis, no promotion or new performance test.
