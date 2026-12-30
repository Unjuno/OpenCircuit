# Active autonomous research

The standing goal remains open. Preserve the phase-specific decision
rules, continue after negative results and keep a new book for each
policy change. The phase 10 seed 1201 check reproduced local_both/net.
Phases 11–14 gave no repeatable evidence for conditional cross-width
translation. Phase 15 produced eight exclusive opportunities per book,
though phase 16 showed sensitivity to control choice. Phase 17 achieved
42/1024 by abstaining, against 51 for Pythia 31m, 50 for native routing
and 42 for mean. Phase 18 attributed 13 of 21 oracle rescues to step one.
No general winner or established scaling law.

Use four CPU threads and 16 GiB RAM. See phase 11 for software and
phase 13 for base inputs. Frozen 14m and 31m, also 70m in phase 14.
Greedy two-token exact match from 16 tokens. Treat all books used in
phases 11–19 as exposed. Calibration seeds are not donor replications.
Keep the distinction between actual held-out wins and oracle coverage.

    bash scripts/check_research.sh
    (cd experiments/19 && python -m unittest && python evaluate.py)

See NEXT_TASK.md for next protocol and experiment-level completion criteria.

Phase 19 failed on both books. Centered effects offered 4 and 1
exclusive hits vs 4 and 3 for constant effects. Move to controlled
context retrieval to reduce single-reference ambiguity.

Phases 20–22 used synthetic three-entry tables. Two two-token answers
must both match. Phase 21 found prior subtraction stronger than static
MLP effects on comma tables. Phase 22 changed all key and answer tokens.
Corrected mean reached 92/256 comma and 78/256 newline. Corrected 31m
won newline with 113/256. Format effects and sample differences remain
confounded. No unconditional winner. Treat seeds 20–22 as exposed.
The research objective is active. Run the offline check above then
follow NEXT_TASK. For new experiments use the phase 21 environment.

Phases 23–25 crossed two punctuation choices and two separators on
identical synthetic tables with the 14m/31m pair. Phase 25 best observed
policy uses the separator default plus 0.05 override margin (393/1024).
It beat mean and separator but did not establish superiority to either
learned comparator. No general winner. Seed 20 bias, seed 23 training
and validation, seeds 23 and 25 tests are exposed. Phase 23 local
states.npz can be regenerated from the phase 11 models on four CPU
threads with 16 GiB available. Run bash scripts/check_research.sh.

Phases 26–31. Frozen override lost to format-only selection on a third
vocabulary. Per-format centering tied fixed corrected mean on the fourth.
Matched substitutions implicated number-word keys more strongly than
answer replacement. See docs/papers/lexical_transfer.md. Retire all
seed 26, 27, 30 and 31 evaluation tables. Source-family comparisons
must control for shared ancestry and prompt conventions.

SmolLM2 (phase 27) shared-base exchange gave 35/512 vs 38 mean with one
exclusive rescue. For that family use experiments/27/reproduction.md.
The same 4-thread CPU host and 16 GiB limit sufficed. Prefer sequential
execution to reduce CPU contention. Raw completion protocol may favor
the base checkpoint. No family-wide scaling conclusion is warranted.

Phase 32 replicated the number-word deficit (1/128 vs 34/128 nouns).
Retire seed 32. The next goal is a causal head test on Pythia using new
tables. Current evidence identifies a task condition, not a reusable head.
Check the complete tracked record via bash scripts/check_research.sh.

Phases 33–38 completed on Pythia 14m and 31m. Head 13 (zero-based
layer 3 head 1) deletion removed all 31 intact paired noun hits on
phase 35. Reusing its downstream logit effect helped 31m but did not
beat 14m. The full phase 38 gate reached 80/256 vs 72 for best donor.
Seven pairs required transfer within this action set. No statistically
established overall advantage over the strongest donor. Reuse the
phase 37 fit features and frozen thresholds. Seeds 33–38 exposed.
Run bash scripts/check_research.sh before the next experiment.

Phase 39 full head 13 gate leads on noun retrieval (321/1024 vs 269
and 182). Its advantage over score-only access is unresolved. Ten
tables survived the phase 40 retrospective oracle. Retire 3901,3902.
Phase 41 preregistered with fresh 4101,4102. Same CPU and donor files.
Phase 41 passed the prospective criterion on 13 out-of-envelope hits, with 340/1024 full vs 278 best donor. Seeds 4101 and 4102 retired. See phase 42 for the new inventory and matched margin.
Phase 42 solved 219 vs 187 and 94, with 12 witnesses beyond convex mixing. Both prospective checks passed. Retire 4201,4202. Current best tested policy remains the phase 39 full gate for this task. No independent family replication yet.
Phase 43 selected flat head 168 vs 169 on SmolLM2 base. Increased deletion NLL on held-out tables. Retire 4301. Run the phase 44 fixed transfer comparison on 4401.

Phases 39–46 recorded. The full head 13 policy leads on both Pythia
noun inventories. Phase 43 selected SmolLM2 base head 168, but fixed
transfer to Instruct solved just 1/128 vs 11 for base. Even a query
oracle stayed at 13. Phases 45–46 found targeting gains beyond position,
while missing over half of transfer rescue opportunities. Read
NEXT_TASK.md for phase 47 reverse transfer. Use four CPU threads and
at least 3 GiB available RAM for the two SmolLM2 files. No independent
family replication of the Pythia gain yet. The standing goal is active.

Completed 47,48,50. Reverse SmolLM2 transfer reached 15/128 vs base
14, a one-pair point gain with inconclusive EM. Phase 48 changed the
strongest Pythia donor with punctuation. Phase 50 cross-fit mixed zero
margin reached 414/1024 vs fixed transfer 350, though on equals alone
transfer led 255 vs 241. These are exposed data. Retire 4701 and 4801.
No single method is established across tasks. Phase 49 inference active
and 51 queued sequentially on four CPU threads. See NEXT_TASK.md.

49,51–54 complete. SmolLM2 gate selected transfer on all 512 test
queries, 29/256 vs 22 for base. Threshold search adds at most one.
Pythia mixed gate 373 vs format rule 368, no established advantage.
Phase 52 fixed self response leads on colon/comma at 231/512 while
transfer leads on equals/newline at 218/512. These are task-specific
controls. Retire 4901,5101,5201. Phase 55 active, 56 queued. Both
use frozen Pythia 14m and 31m, CPU with four threads. No scaling claim.

Through 58 complete. Phase 55 selected 402/1024 vs mixed 386, unresolved.
On crossed delimiters the phase 56 gate reached 177/512 vs simple
confidence 175. The same gate scored 42/1024 on natural prose and
degraded NLL vs mean. Retire 5501,5601 and books 158,768. No general
winner. Phase 59 running on titles 46,140,215,514 with four CPU threads.
Use the same frozen 14m and 31m. No additional learned weights.

Through phase 64 complete. 59 and 60 did not replicate a general
prose benefit of head 13. Phase 61 selected head 11, 38/1024 vs 37
for calibrated interpolation. Phase 62 signed forecasts failed.
Phase 63 exposed-book rank signal persisted on two fresh titles in
64, yet MSE improvement only cleared the bound on one. No established
prose improvement or scaling trend. Retire all sample books in phases
59–64. Phase 65 uses new books 829 and 7300, CPU, four threads.

Through 70 complete. Phase 65 magnitude ranks correlated on six
pair-title cells but simpler weighted norm products led in 67.
Targeting large responses and flipping signs failed to give a
general gain (68–69). Phase 70 on 128 fresh lookup tables showed
70m transfer at 109/512 vs 169 for to31, 168 self and 141 mean3.
The extra path added 11 oracle opportunities. Retire seed 7001 and
all phase 65–69 texts. Phase 71 is running on fresh 7101. Four CPU
threads and 16 GiB RAM available. Three donor files in /tmp/14,
/tmp/31, /tmp/70. The locked phase 56 gate is checked against all
2,048 original decisions. No established scaling gain. See NEXT_TASK.md.

## Active checkpoint through phase 82 protocols

Supersedes earlier running statuses. Phases 71–78, 80 and 81 are
complete. Retire seeds 7101, 7301–02, 7401, 7601–02, 7701–02.
Reserve 7901, 8101–02 and 8201–02 permanently as well. The incumbent
phase 56 selector remains the reference on two-token lookup. The
phase 71 learned override lost one pair. Shared-first-token switching
gained seven pairs in 74, inconclusive vs incumbent despite beating
matched random switches retrospectively in 78. Longer generation
failed in 73 and 76. Suppressing the final separator recovered 23
of 279 early endings (81). In prompt-constrained ranking (77), fixed
self scored 170/512 vs gate 158, best donor 155 and mean 122.
There is no confirmed multi-family gain.

Phases 79 and 82 are running on CPU (four cores, 16 GiB RAM,
local /tmp/14, /tmp/31 and /tmp/70). Each uses 256 fresh tables,
four renderings and two queries. 79 tests the shared-prefix rule
against incumbent and stratified random expectation. 82 tests
specificity against six controls including scale and neighbor head.
Completion requires locked tests, raw audit, interval recount,
analysis of either sign and PR sync. Continue with new hypotheses.
Run tail /tmp/log79 and tail /tmp/log82 then follow NEXT_TASK.md.

Phase 83 found similar point improvements at both endpoints but
no positive lower bound at the first. Phase 84 reserves 8401 and
8402 for all-key rotation. Require robust hits across all three
positions and middle-position gain per experiments/84/hypothesis.md.
The existing queue starts 84 once 79 inference ends. Use tail
/tmp/log84 and check for a writer before resuming. Cost budgets
for all three active sweeps are in cost.json. No models updated.

## Current checkpoint after 84

Phases 79, 82 and 84 complete. Retire all their tables. Shared
switching beat matched random but gained only 7/1024 over incumbent
with an interval including zero. Fixed Pythia self is the strongest
observed constrained method in 82 (355/1024 vs 290 donor, 273 mean,
327 gate). Phase 84 confirmed a middle-query gain but all-position
advantage over mean is unresolved. No multi-family conclusion.
Phase 85 uses SmolLM2-135M base, previously selected head 168,
64 fresh endpoint tables (reserve 8501/8502), both modifier orders
and both familiar formats. Running on three CPU threads, local
/tmp/SmolLM2-135M and /tmp/14/tokenizer.json. Run tail /tmp/log85.
Completion requires 32 batches, hash check, three adjusted contrasts,
analysis, recount and PR update. See NEXT_TASK.md. Goal remains active.

## Current checkpoint after 93

All runs through 93 completed. Retire all evaluation seeds through
9302. No active writers. Pythia self gains depended on ranking
(86). Order-aware scoring beat confidence switching descriptively
(91). Calibrated overrides added only one query (88). SmolLM2 head
168 improved conditional likelihood in 90. Scale alone beat unscaled
self in 92. At equal scales in 93 self improved token log probability
by 0.199 and 0.180 nats on 64 matched tables but solved only 2/256
pairs. Best observed phase 93 likelihood was scaled self. No established
cross-family ability gain, no new donor training. Tests and recounts
85–93 passed. CPU four threads, RAM 16 GiB, local /tmp/SmolLM2-135M.
Next run python verify.py then follow NEXT_TASK.md. Require fresh
prose, matched multipliers, adjacent control and clustered intervals.

## Current checkpoint after 95

No running writers. Phases 94–95 completed on frozen SmolLM2 base
using twelve Gutenberg books in /tmp/books94. Retire sampled windows.
No reliable prose gain (10/192 hits each). Head 168 half amplification
was strongest at unit scale among the repeated paths, 72/96 vs 70
base. Interaction +0.0748 nats/token. Repeated prompt contains the
answer. Open question is harm from misleading repetition. Use four
CPU cores, local /tmp/SmolLM2-135M, python verify.py and NEXT_TASK.md.
Require adjusted intervals, harm counts, checksum and replay.

## Current checkpoint after 98

All writers finished. Retire positions from phases 94–98. Frozen
SmolLM2 on 12 Gutenberg titles showed false-copy interference (96).
An unlabeled median calibrated on four books (97) improved balanced
likelihood on eight books even with selected distractors (98).
Gate −2.8991 vs base −2.9257 and always amplified −2.9354. Zero
of 56 misleading suffixes recovered. This is a likelihood result
only. No demonstrated general generation gain. Next test prefix
removal per NEXT_TASK.md. CPU four threads, /tmp/books94 and
/tmp/SmolLM2-135M. Run python verify.py. Require new disjoint
positions, matched intact comparisons, harm counts and recount.

## Current checkpoint after 101

All runs complete, no active writers. Retire all positions in 94–101.
Frozen SmolLM2 on eight books, 120 paired targets in 101, balanced
conditional mixture −2.584 nats/token vs full −2.780. Unconditional
mixture contrast unresolved. Six valid losses and no false-cue
rescues. No training. Context controls alone can improve likelihood.
Current priority is to isolate incremental donor response over
these controls with fresh inputs. CPU four threads and local
/tmp/SmolLM2-135M and /tmp/books94. Run python verify.py then
NEXT_TASK.md. Require both matched ablation and greedy damage audit.

## Current checkpoint after 104

All writers finished. Retire positions from 102 (91–98%) and 104
(5–9%) along with all earlier windows. Incremental response vs
context-only routing +0.0073 nats/token with interval crossing zero.
No evidence of ordered damage among false cues in 103. Base had
the strongest raw donor likelihood in 104. Transfer to Instruct
did not change its four hits in 128. No established cross-donor
gain. Next use independent prose for functional selection and
confirmation per NEXT_TASK.md. Local SmolLM2 base and Instruct
in /tmp, four CPU threads. Run python verify.py. Require separate
screen and held-out works, paired controls and frozen checksums.

## Current checkpoint after 107

All writers finished. Phase 105 used four screening and eight
confirmation authors in /tmp/books105. Retire sampled windows and
107 first eight midpoints. Selected head 268 tied base at 4/128
suffixes, probability mixing reached six. Selection recurred in
120/256 bootstraps. Larger layer 29 MLP response hurt base.
No confirmed cross-donor gain. Best prose likelihood in 107 was
intact base. Use four CPU cores, local phase 27 donors. Run python
verify.py and follow NEXT_TASK.md. Require fresh windows, matched
amplitude, clustered comparisons and tracked failure counts.

## Current checkpoint after 110

All writers complete. Retire 108 remaining midpoints, 109 quarter
positions and 110 three-quarter positions in /tmp/books105. Matched
amplitude mitigated MLP damage but added no hits. The tenth step
failed superiority. A four-coefficient gate fitted on 180 tokens
selected 48/360 positions on eight other books, six hits in 120,
unchanged from intact base. Best mean likelihood in 110 remained
base. Four CPU cores, frozen phase 27 SmolLM2 donors. Run python
verify.py and follow NEXT_TASK.md. Next require incremental predictive
power beyond base uncertainty, disjoint windows and explicit costs.

## Current checkpoint after 113

All writers complete. Retire 111 one-eighth and 113 three-eighths
starts in /tmp/books105. Intact donor features failed to improve
prediction MSE and oracle switching reached zero on 111. On fresh
113 prompts, union of top four each tied base four at 21/120 and
trailed base eight 31/120. Realized list sizes differ. Coverage
is an upper bound only. No confirmed capability gain. CPU four
threads, phase 27 SmolLM2 donors, no GPU required. Run python
verify.py and follow NEXT_TASK.md. Require matched realized list
sizes, causal rollout checks and exact counts.

## Current checkpoint after 116

All inference writers finished. Retire 114 five-eighths and 115–116
seven-eighths windows. Equal-width union tied mixture 24/120. In
115 free transfer gained four valid hits vs Instruct but increased
false copies. Phase 116 frozen gate tied transfer on valid hits
44/56 and reduced false copies to 28/56. It failed strict accuracy
superiority over Instruct and mixture. No misleading recovery.
Four CPU threads, phase 27 frozen SmolLM2 pair. Run python verify.py.
Next require independent works, the same frozen gate, matched
controls and explicit reporting of both benefits and harms.

## Checkpoint 117–120

The earlier valid gain disappeared on 12 independent works.
Unit copy penalties changed rankings. Frozen SmolLM2-135M and
Instruct switching plus head 168 lost one utility point against
intact switching on 36 new targets. Probability mixture led valid
accuracy (30/36). Neither self nor transfer expanded the union on
84 targets across 117 and 119. Retire all starts and midpoints.
These findings constrain this response and task only.

## Phase 121

Retire first-quarter positions. On 36 paired order reversals,
score-copy led at 66/72 vs transfer 37, mixture 37 and Instruct
38. No transfer-only recovery. No evidence for general capability
growth. Use 4 CPU cores, 16 GiB and phase 27 files plus books117.
Run python verify.py then cat experiments/122/hypothesis.md.
Complete the harder replication with frozen hashes, intervals,
both orders and an updated PR. No independent family claim.

## Current checkpoint after 122

Retire three-quarter windows as well. Hard display scoring led
56/72 vs transfer 31 and mixture 32. The latter two allow arbitrary
strings. No response-only win. All writers finished, frozen hashes
checked. See NEXT_TASK.md for 123 on the same CPU and models.
Run python verify.py then cat experiments/122/analysis.md.
Complete a matched candidate test with adjusted paired intervals
before deciding whether to learn a new selector.

## Current checkpoint 123–126
Matched likelihood tests tied transfer, Instruct and mixture at
28/36. Development-selected head 9 fell below base (22 vs 24 of
36). Even a retrospective convex chooser added zero feasible hits
over controls on development and test. Skip fitting that router.
Retire three-eighth and nine-sixteenth samples. All writers done.
Use phase 27 models, 105 and 117 works, 4 CPU cores and 16 GiB.
Run python verify.py then cat experiments/125/run.py. Next check
MLP responses on fresh positions, lock selection, test and assess
convex reachability. Independent model replication remains open.

## Current checkpoint after 130
Retire 11/16 and 13/16 positions. Development-selected MLP 14
reached 27/36 vs base 29. Positive 2 and reflected 20 each
showed one retrospective opportunity but neither replicated on
72 new positions (46 vs 49 base and mixture). Current task leaders
are intact base and mixture. No confirmed capability gain.
Frozen phase 27 SmolLM2 pair, 105 and 117 books, four CPU cores,
16 GiB. All writers finished. Run python verify.py and inspect
experiments/127/run.py. Complete direct recipient-state substitution,
paired tests, reachability analysis and PR update next.

## Current checkpoint 131–138
Direct SmolLM2 MLP substitution and joint paths failed superiority.
Frozen Pythia 14M to 31M response routing is the current descriptive
leader on 137 (128/192 vs 122 best intact, 121 mixture). Five new
hits, nine rescues and three losses. Matched random tail .315,
no established selection advantage. Retire 131, 134, 136 and 137
positions. No free generation or cross-task claim. All writers
finished. Four CPU cores, 16 GiB, phase 11 donors and 137 books.
Run python verify.py then cat experiments/138/analysis.md.
Complete a fresh matched disagreement test and update PR 1.

## Current checkpoint after 144
Frozen Pythia 14M and 31M. Phase 139 gate 130/192 vs 125 donor.
Phase 141 five-way ranking on 768 new cues across 16 reused books
gave 492 confidence, 489 expanded scorer, 481 gate and 471 donor.
No confirmed gate advantage or sustained layer gains. Confidence
is descriptive leader and needs prospective replication. Exact
cue overlap with six prior splits was zero. Retire .12, .24,
.37, .53, .67 and .81 offsets. All inference writers finished.
Four CPU cores and 16 GiB suffice. Run python verify.py then
cat experiments/141/evaluate.py. Next complete the locked
confidence test on separate works, record paired uncertainty and
update PR 1. No generation or frontier claim.

## Current checkpoint 145–149
Pythia gap 466/768 vs best donor 448 and expanded scorer 467
on 16 new authors. The adjusted gap vs donor includes zero. No
replicated joint success. With 70M recipient a 14M-only response
bank led at 136/192 vs 135 pooled. No diversity gain at equal
width. Retire .12, .24, .37, .53 and .67 on 145 works. The .81
groups were constructed only for spacing. Use a new .92 offset.
No running writers. Four CPU cores, 16 GiB, phase 70 models.
Run python verify.py then cat experiments/148/run.py.
Next complete a candidate-free paired generation test with
frozen checksums, adjusted intervals, damage and compute records.

## Current checkpoint 145–154
Pythia 14M/31M/70M frozen. Separate authors and donor scaling
did not confirm gap superiority. Phase 150 free EM 2/192 tied
70M with worse first hits and NLL. Phase 152 restricted sequence
gap 119/192 vs 106 for 70M. Phase 154 learned intact blend led
descriptively at 4.60439 nats/token vs 4.60467 expanded. No
response advantage established. Retire .92 offsets on both 145
and 141 works. All writers finished. Four CPU cores and 16 GiB.
Run python verify.py then cat experiments/154/analysis.md.
Next test longer natural contexts with frozen blends on unused
positions. Require superiority over learned intact as well as
donors and simple mixture. Preserve paired intervals and free EM.

## Current checkpoint after 163
The 155 context test did not show greater incremental MLP value.
Frozen 14M head responses into 70M passed short-context NLL tests
on 158 (gain 0.00443 over learned intact) but missed EM and did
not retain NLL superiority on 163 (+0.00075, interval crosses zero).
No reliable improvement over learned intact mixing. On 163 the
five-head mixture led NLL descriptively and solved only one prompt.
Retire .45 on 141 works and .34 and .55 on 134 works. Training
and test hashes passed. All writers finished. Four CPU cores,
16 GiB and phase 70 checkpoints. Run python verify.py and inspect
experiments/156/fit.py. Complete a donor-width contrast with
independent fit, locked evaluation and matched controls next.

## Current checkpoint after 169

Pythia 14M and 31M responses into 70M. The 31M bank did not beat
the 14M bank. Pooled NLL led on 165 (4.58341, 288 prompts), while
the 14M bank led on 167 (4.63862, 192 prompts). No reliable joint
gain over either single bank. Pooled and intact EM tied at 4/192.
Temperature control did not establish replicated superiority.
Retire .85 on 134 works and .97 on 141 works. All writers finished.
Use four CPU cores, 16 GiB and phase 70 models. Run python verify.py
then cat experiments/168/analysis.md. Next test whether simultaneous
internal head interventions add information beyond score mixing.
Require held-out comparisons with additive effects and intact mixing,
frozen checksums, resource accounting and a PR update.

## Checkpoint 173
Frozen Pythias, 192 training prompts and two disjoint 288-item
windows on 24 recurring works. Retire .17 and .73 on 134 books.
Learned intact mixing led NLL on both. Joint ranking failed to
produce new EM over 70M. Magnitude transferred but utility did
not rank reliably. Next run python verify.py and cat NEXT_TASK.md.
Use four CPU cores and 16 GiB. Require a locked context ablation
with adjusted comparisons and no donor updates before scaling.

## Checkpoint 176
174 and 175 retire .04 and .43 on 134 books. On 175, 192 train,
96 calibration, 96 validation and 288 test prompts. Frozen Pythias.
Learned intact blend led test NLL 4.547004. Conditional routing
failed validation and token oracle found zero extra full hits.
The action set limits this sample. All batches saved. On four CPU
cores and 16 GiB run python verify.py then cat NEXT_TASK.md.
Next require a measured SmolLM2 action ceiling and recorded costs
before fitting another gate. No independent capability gain established.

## Checkpoint 181
Related SmolLM2 135M base and Instruct. 177 and 178 use 192
development prompts. 179 uses those plus 96 calibration, 96
validation and 288 test prompts. Retire .63 on 167 and 134 titles
and .28 on 167 under this tokenizer. Base led test NLL on 179
and 181. The learned gate failed to rescue a full continuation
over base. Fixed reflection on 192 items gained one novel hit
and lost one base hit. No net gain. No pending model writers.
Four CPU cores and 16 GiB suffice. Run python verify.py and
cat NEXT_TASK.md. Require matched perturbation controls before
attributing new hits to transferable direction.

## Checkpoint 188
Frozen SmolLM2 base and Pythia 14M, ByteLevel vocabulary overlap.
Use four CPU cores and 16 GiB. The 192-item 184 training screen
did not generalize. Retire .49 on 134 works (288 items) and .78
on 167 works (192 items) under SmolLM2. Base led NLL or tied
intact on both. Phase 187 had no novel full hit over controls.
188 detected weight instability. Cause and native donor comparison
remain open. All batches saved. Run python verify.py and cat
NEXT_TASK.md. Require excluded-book diagnostics before enlarging
the bank. No evidence here for frontier-scale extrapolation.

## Checkpoint 198
Pythia 14M head 6 masked only on the third output is the leading
local intervention on visible crossed dates. Fresh 480 tables,
1440 queries, 109 vs 23 intact greedy matches. Only four groups
reached two hits. No verified integrated gain. Cross-model transfer
failed in 195. All batches saved. Use four CPU cores, 16 GiB and
phase 70 checkpoints. Run python verify.py then cat NEXT_TASK.md.
Require paired lookup harm and transposition rescue measurements
before learning a gate. Keep the 198 tables out of selection.

## Checkpoint 208
Fixed-format paired lookup and crossed dates. Local 14M prompt
gate passed 202. The 70M prompt gate on 14M led learned policies
in 204 (30.21% balanced EM on 1280 queries) but its lead over
the local trigger was inconclusive and the parser reached 30.26%.
The 203 format shift broke gating. 205 did not fully recover it.
207 isolated a 91264-scalar QK controller for a 48-token alphabet
and matched the reference decisions. The 14M slice led there.
208 reused those outputs. No independent-family gain established.
All model batches finished. Use four CPU cores and 16 GiB. Run
python verify.py then cat NEXT_TASK.md. Require rotary-preserving
controls and new evaluation tables before attribution claims.

209–213 supersede the preceding next steps. Disruption reduced task
AUC but did not isolate EM benefit. Phase 211 fitted rescue and harm
on 480 tables, calibrated on 160 and selected A on 160. The fresh
480 tables of 212 are now consumed, including full controls in 213.
A at 28.99% beat both donors and averaging but failed to establish
superiority to either trigger. Parser 30.07% remains strongest deployable
control on these tables. Frozen checks passed. No incomplete batches.
Use the same CPU budget. Run python verify.py and cat NEXT_TASK.md.
Require independent tests against refitted controls before attribution.

Phase 214 is complete. Another 480 tables consumed. Matched refits
failed joint attribution against local. Parser led at 28.30%.
No jobs pending. Next run python verify.py then cat NEXT_TASK.md.
Require a change in month outputs before investing in further gates.

215–217 complete. Train-only head screens retained suppression plus
inversion. Fresh pair_test is consumed. Parser pair leads 28.09%,
A pair 26.32% failed confirmation. SmolLM2 113/128 on training
examples warrants a matched comparison. No pending batches.
Use four CPU cores and 16 GiB. Run python verify.py and cat
NEXT_TASK.md. Require matched string-level outputs and measured
exclusive headroom before new cross-family routing.

218–222 complete. All jobs finished. 218 covers original tables.
219 consumed 32 training and 48 validation tables on a new format.
220 used 128 new tables, reused for 221–222. Parser led at 50.91%
vs 49.35% cross-family and 47.01% intact. No unique donor gain.
Strong structural AUC .950 failed to target within-task rescue.
Checkpoints under /tmp, four cores and 16 GiB. Run python verify.py
and cat NEXT_TASK.md. Require direct event prediction on fresh data
before scaling. The long-term objective remains open.

223–227 complete. Direct event routing failed 223. Last-only
amplification of SmolLM2 layer 23 head 0 passed 225 (52.95%
balanced EM on 192 altered-format tables vs 48.70% intact).
226 reused 225 and beat three intact donors and two ensembles.
The 220 cross-model gate scored 51.74%, below unconditional.
No unique donor value established. Original-format 227 (96 tables)
had zero rescues, only one reachable miss. All splits consumed.
Four CPU cores and 16 GiB suffice. No batches pending. Run
python verify.py then cat NEXT_TASK.md. Require matched-template
evidence and pre-action selection before any generalization claim.
The overall research goal remains active.

228–231 complete. The period consistently increased last-only
opportunity in 48 matched tables. No consistent arrow effect.
The 225 last-digit action remains a template-specific result.
On addition 229 achieved 41/320 vs 36/320, inconclusive. The 230
tens suppression lost four on 128 validation queries. The 231
training audit found overshoot and no EM benefit from halving.
No validated arithmetic improvement. Keep 229 and 230 validation
closed. Use the 96 training rows only for further screening.
Four CPU cores, 16 GiB, local frozen SmolLM2. No unfinished jobs.
Run python verify.py then cat NEXT_TASK.md. Require held-out
benefit beyond both single actions before claiming synergy.
The long-term goal remains active.

232–238 complete. Instruct led intact donors on addition. Attention
exchange tied it on training. Eight-head tens scaling gained six
on 320 new pairs but failed the six-control test. Replaying on base
lost one. Across ten new blocks the change was −5/160. All splits
through 238 consumed. No unfinished batches. No validated arithmetic
gain. Use four CPU cores, 16 GiB and the two phase 27 checkpoints.
Run python verify.py then cat NEXT_TASK.md. Require prompt-stable
rescue before investing in new conditional routing. Goal remains open.

239–243 complete. Reused diagnostic grid of 32 training operands
times ten demonstration blocks. Intact Instruct led routing
controls at 176/320. State regression reached 167 and dual tens
confidence 168. Fixed-token cache replacement reached 177 with
no reliable gain. Key and value patches reproduced 6 and 7 of
14 selected output changes. No evidence for dominance or transfer.
Four CPU cores, 16 GiB. All batches finished. No new held-out
pairs consumed. Run python verify.py and cat NEXT_TASK.md.
Require gains above both host and mixture with donor controls
before a fresh test. Long-term goal active.

244–250 complete. Late cache transfer missed the two-hit gate.
The 245 list task has 48 training triples, one demonstration and
71 held-out triples consumed by 248–249. No unused unordered
distinct three-digit sets remain. Best held-out selector reached
52/142 vs average 49 without confirmed superiority. Pythia
repeated the example and missed every training query. No model
updates, no pending jobs. Use four cores and 16 GiB with phase
27 checkpoints. Run python verify.py then cat NEXT_TASK.md.
Demand actual new exact answers and no tuning on held-out triples.
Long-term goal active.

## Through 258
Training-only 254–256 gains failed length confirmation. Best
observed 257 static arm scaled Instruct 14/128 vs original base
12 and mean 8. Learned 11 tied task-only, missing six of eight
novel opportunities. No verified winner. Two disjoint four-item
panels used 64 sets each with both operations per set. No jobs
pending. H4 and H5 remain open. Use phase 27 CPU checkpoints,
four cores and 16 GiB. Run python verify.py then cat NEXT_TASK.md.
259 must isolate within-length transfer with untouched multiset
groups, paired controls, frozen checksums and full answer metrics.
Independent families and scaling remain unresolved. Goal active.

## Through 265
Frozen 254 scales plus 15 unique Instruct Q/O head slices in
SmolLM2 base reached 63/180 on final repeated-digit triples,
ahead of original base 54, probability mean 49 and scaled base
62 by count. Superiority failed grouped testing. Current simplest
competitive action is scaled base. No verified cross-model winner.
Task used nine greedy tokens for sort and reversal, disjoint
30-group exploration, validation and final partitions. All
repeated-digit groups consumed. 265 shows narrow digit coverage.
Run python verify.py then cat NEXT_TASK.md. Phase 266 requires
a paired demonstration comparison, frozen fingerprints, full
EM and digit-conditioned effects. Use 4 CPU cores, 16 GiB
and phase 27 checkpoints. No pending batches. Goal active.

## Through 273
Example substitution erased the repeated-digit import advantage.
Best confirmed method on one fixed retrieval schema is Pythia
31M and 70M amplified probability mean, heads selected by prompt
attention contrast in 268. On 10 seeds of 32 unseen tables each,
173 exact three-token answers vs mean 128 and intact 70M 92.
Vocabulary shift missed the scaled-single comparison. SmolLM2
replication failed. No general circuit integration claim. No
fitting or pending jobs. Next run python verify.py and cat
NEXT_TASK.md. Phase 274 needs 4 CPU cores, 16 GiB and phase 70
files. Complete the matched controls and archive all draws before
further scaling. Research goal remains active.

## Through 282
Strongest observed Pythia retrieval actions tie at 267/320 on
281 (four records, three generated words, 10 seeds). Uniform
probability averaging after factor-four head scaling gained
140 vs intact mean. Ranking superiority failed. Oracle choice
of an amplified donor reached 279, unavailable at inference.
H5 and independent-family transfer remain unresolved. The
stronger scaled single explains much of the gain. All held-out
panels closed. Run python verify.py then cat NEXT_TASK.md.
Four CPU cores and 16 GiB with phase 70 files suffice. Require
a registered multi-action ceiling and paired controls before
investing in new routing fits. No pending batches. Goal active.

## Through 291
Pythia scale calibration replicated on ten independent four-record
seed blocks in 291. A factor of 1.5 beat four on 14M, with the
opposite sign on 31M and 70M. Five-record union reached 343/400
vs 149 intact mean, but multiplier averaging scored 346 and
the original superiority gate failed. No uniquely best method.
The third donor failed exploration. Conditional adoption, donor
independence and broader tasks remain unresolved. No pending
batches. Use four CPU cores, 16 GiB and phase 70 checkpoints.
Run python verify.py then cat NEXT_TASK.md. Complete a 14M
opportunity audit before any fit. Do not tune on closed panels.
The overarching goal remains active.

## Through 300
Repeated-bigram continuation (four greedy tokens) demonstrated
lower estimated compute vs scaled triple in 297, but the
copy indicator reached 232/1000 vs 226 for the 14M-state
router. On unseen vocabulary both router and scaled 14M
scored 58/500. No general winner. Prompt-only algorithm solved
all 2100 rows. H4 harm prediction, H5 synergy and scalability
are unresolved. All evaluations closed. Run python verify.py
and cat NEXT_TASK.md. Four cores, 16 GiB and phase 70/27 CPU
files suffice. Require a new registered non-copying exploration,
deterministic control and matched full-output evaluation before
more fitting. No pending batches. Research goal remains active.

## 310 · Numeric transfer

301–310 closed, no pending batches. Calendar Q/O transplant tied
the mean on five-name prompts (68/76). Numeric 306 best model
Instruct 45/64, probability mean 47, transplant 43 and deterministic
rule 64. No Pythia-only rescue. Extension failed the paired test.
First units digit leads errors in all three step-three panels.
H4 localized repair remains open. No cross-task winner. Use four
CPU threads, 16 GiB, phase 27 cached models. Run python verify.py
and cat NEXT_TASK.md. Require two exclusive hits at <=1 base loss
on fresh starts to advance to fitting. Keep ongoing goal active.

## 312 · Single substitution ceiling

311 closed the 35 remaining step-three starts. Base and local
7, full 5, Instruct 13, mean 11. 312 conditional digit 9 with
two exclusive answers, oracle 11. Single substitution cannot
win here. No training and no open batches. H5 and general
scaling unresolved. Four CPU cores, 16 GiB, phase 27 cached
SmolLM2 pair. Run python verify.py and cat NEXT_TASK.md.
Require positive net and two exclusive hits for 313 escalation.

## 316 · Verb pair discovery

313 joint substitution failed. 314–316 best exploratory
base 31/40 rotated, mean 30. Delimiter switching and veto did
not surpass the strongest intact path. Repetition is both
useful and harmful. No donor extraction under the 314 rule.
H4 selective suppression unresolved. 34 unused verbs remain.
No pending batches. Four CPU cores, 16 GiB and phase 27 files.
Run python verify.py and cat NEXT_TASK.md. Require two exclusive
gains and superiority vs base and mean before confirmation.
Goal active.

## 321 · Local specificity without new coverage

317–319 gradient-selected attenuation 28/40 vs disjoint
controls 21–25, original base 30, probability mean 28.
320 post-hoc ceiling 30. 321 reversed factorization added
one new pair only. No qualifying router. No training updates.
Original order base 30, rotated base 31 on reused discovery.
34 verbs unused. H4, H5 and general scaling open. No jobs
pending. Four CPU cores, 16 GiB, phase 27 cached checkpoints.
Run python verify.py and cat NEXT_TASK.md. Next screen needs
two exclusive and positive net before fitting. Goal active.

## 329 · Geography closed, GPT-2 now available

322–326 discovery best search contrast 13/36 missed its rule.
327 locked sequence scoring 9/26 vs 6 intact and 5 mean. No
confirmed superiority, one exclusive hit. The entire country
panel is closed. 328 GPT-2 5/36 and student zero. 329 cache
replay matched 180 tokens. No pending batches. H1, H4, H5
and general scaling unresolved. The 34 verbs remain unused.
Four cores, 16 GiB and /tmp/oc-gpt2 and /tmp/oc-distilgpt2
per 328. Run python verify.py and cat NEXT_TASK.md. Require
two unique cases each before circuit selection on a fresh
screen. Keep the autonomous objective active.
