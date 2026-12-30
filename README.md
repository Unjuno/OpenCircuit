# OpenCircuit

Can we assemble useful computation from frozen Transformer blocks while preserving answers the original models already get right?

OpenCircuit studies how to identify **when a block should intervene**. We measure gains over both the best individual donor and a simple ensemble, and count correct answers lost along the way. The long-term question is whether reusable computations from public models can accumulate at very large scale with limited additional training. The experiments run on CPU, including public Pythia and SmolLM2 checkpoints. No frontier or trillion-parameter performance has been demonstrated.

[日本語の研究概要](RESEARCH.ja.md) · [Run the experiments](REPRODUCE.md) · [Phase 10 design](experiments/10/README.md)

## Pilot results

On four-integer addition, the model must return both decimal digits correctly. The gate can leave the ensemble unchanged or select a one- or two-block substitution. Transformer weights stay fixed after donor training. Each local gate needs **750 labeled calibration examples** and evaluated interventions.

| Phase 10, ten held-out banks | Exact match | Fixed errors vs ensemble | Broke correct answers | New beyond all donors and ensemble |
|---|---:|---:|---:|---:|
| Best individual donor per bank (test hindsight) | 71.76% | — | — | — |
| Mean logits | 78.27% | 0 | 0 | 0 |
| Output-only local gate | 81.13% | 261 | 46 | 37 |
| Internal + output, conservative | 80.56% | 185 | 13 | 27 |
| Internal + output, net gain | 83.04% | 460 | 102 | 65 |

[Per-bank counts](experiments/10/sum_policies.csv) · [Exclusive gains](experiments/10/verified_summary.json) · [Digits control](experiments/10/digits_policies.csv)

The net-gain gate beat mean logits on all ten addition banks. Compared with the output-only gate, it won nine times. On noisy handwritten digits it fell from 79.33% to 79.22%. A conservative threshold with zero validation damage still lost 13 correct addition answers on test. A predictor trained on other banks transferred poorly. The same test items recur across banks, so 7,500 evaluations represent 750 unique test inputs. The two digits are predicted in parallel. These are not free-form text generation results.

## Research record

| Phase | Question | Evidence |
|---|---|---|
| [01](experiments/01) | How do raw and aligned substitutions behave? | Two 144-row tables. Historical similarity diagnostics only. |
| [02–04](experiments/02-05) | Can functional proxies predict composition and synergy? | Composition, automatic descriptors and intervention scripts with fresh default-run results. |
| [05](experiments/02-05/README_phase5.md) | Can separate rescue and harm models rank candidates? | 4/30 top-one wins despite 26/30 hindsight opportunities. |
| [06](experiments/06/README.md) | Does learned search beat random selection? | Best observed strict win rate 7/20, hindsight opportunities 18/20. |
| [07](experiments/07) | Does depth alone help? | Up to 32 donors and 96 block calls. Serial composition sometimes collapsed. |
| [08](experiments/08/README.txt) | Do parallel paths protect existing answers? | Mean logits won 13/16 at 32 donors on product comparison. |
| [09](experiments/09/README.txt) | Can cross-circuit interaction repair unanimous errors? | Guarded residual routing recovered 8 with zero unanimous losses in that sample. |
| [10](experiments/10) | Can native activations guide interventions? | Task-dependent gains and limited transfer. |
| [11](experiments/11) | Can cross-width Pythia patches beat mean logits? | Both learned policies abstained on every test window. |

The binary tasks in phases 7–9 were probes. Output format is unrestricted. Within-bank common ancestry makes transfer to independently trained public language models an open question. A next experiment should compare independently trained public models, record actual inference and calibration costs, and hold out entire tasks and model families.

## Public models

[Phase 11](experiments/11/analysis.md) tested Pythia 14m and 31m.
On Alice, fixed attention translation scored 55/1024, matching native-only
routing. Learned patch selection scored 52, identical to mean logits.
A separate post-decode selector tied mean at 41/1024 on Frankenstein.
See [research state](RESEARCH_STATE.md) for open questions.

[Phase 12](experiments/12/analysis.md) tested attention translation against
attenuation and unrelated updates on Moby Dick. Fixed transfer rescued
zero mean errors and lost two correct answers. Even perfect selection
between these two paths would tie mean on this sample.

## Candidate availability and routing

[Phases 13](experiments/13/analysis.md) and [14](experiments/14/analysis.md)
examined early and late translated branches, with a second source size.
They failed the two-book control criterion. In [phase 15](experiments/15)
we instead removed final branches to measure their native logit effects.
Adding a fraction of these effects to mean logits produced a candidate
set with eight exclusive hits on each development book. This counts
opportunities under hindsight selection. [Phase 16](experiments/16)
found that an equal-size control set often covered more on one book.
[Phase 17](experiments/17) evaluates selection on a third book.

On Huckleberry Finn the branch gate abstained, scoring 42/1024 vs 51
for the strongest donor. A hindsight ceiling of 63 included 21 potential
rescues, 13 requiring a different first token. See [phase 18](experiments/18)
and [phase 19](experiments/19) for step attribution and common-effect controls.
Run `bash scripts/check_research.sh` to verify the tracked counts through
phase 72 without downloading model weights.

## Paired retrieval

[Phase 20](experiments/20) asks for two values from the same synthetic
table, requiring both answers in full. [Phase 21](experiments/21)
failed to establish a branch-specific advantage over subtracting a
scaled mean output. In [phase 22](experiments/22), that correction
improved comma-format mean logits from 67 to 92 of 256 paired successes
on disjoint vocabulary. On newline tables corrected mean reached 78
vs 113 for corrected 31m alone. No general integration win.

## Crossed formatting

[Phase 23](experiments/23) held tables fixed across four formats.
The learned router scored 367/1024 vs 377 for the separator rule.
[Reassigning decisions across tables](experiments/24) reduced hits.
On fresh tables [phase 25](experiments/25) learned overrides of the
separator rule scored 393 vs 372 for the rule and 388 for the original
router. The adjusted difference from the original router included zero.

[Phase 26](experiments/26) changed all 48 task vocabulary IDs. The
frozen hybrid reached 430/1024, above raw mean (332) and below a
format-only selector (443). The phase 25 advantage did not replicate.

[Whole-table reassignment](experiments/28) suggested the action mix
changed under vocabulary shift. [Centering decision scores](experiments/29)
helped on exposed data, but on [number-word keys](experiments/30) the
adjusted router tied fixed corrected mean at 67/1024. This setting
simultaneously changed the keys and both answer words.

The [lexical transfer research note](docs/papers/lexical_transfer.md)
summarizes matched comparisons, permutation controls and limitations.
[Phase 31](experiments/31) separated changes to keys and values on
identical tables. With fixed corrected mean, replacing letter keys
by number words alone reduced paired retrieval from 53/128 to 3/128.

[SmolLM2 branch exchange](experiments/27) compared base and instruction
checkpoints from one lineage. A validation-selected half replacement of
the final MLP update reached 35/512 vs 38 for mean logits. Both donors
used raw text. This is a separate family test, not a size comparison.

[Matched key lists](experiments/32) yielded 39, 21, 1 and 34 paired
hits out of 128 for lowercase letters, uppercase letters, number words
and nouns respectively. These are effects of the particular lists.

## Attention head interventions

[Screening 24 heads](experiments/33) identified a strong dependence on
layer 3 head 1 of Pythia 14m. [Controlled replication](experiments/35)
reduced paired noun retrieval from 31/128 to zero after removing that
head. [Adding half the logit difference](experiments/36) to 31m on
fresh tables improved it from 5 to 29, below the 14m source's 35.
The difference includes downstream computation.

[Conditional routing](experiments/37) reached 59/192 vs 47 for the best
raw donor. In the [held-out feature and action ablation](experiments/38)
the full policy solved 80/256 vs 72 for that donor. Seven solved pairs
required the transferred effect among the tested paths. The adjusted
interval vs the strongest raw donor still included zero.

On [1,024 new tables](experiments/39), routing solved 321 vs 269 for
the best donor and 182 for mean logits. The simultaneous interval
for improvement over the best donor was +2.73 to +7.42 percentage
points. The comparison against routing with head scores alone remained
inconclusive. [Ten successes](experiments/40) were beyond even
token-specific convex interpolation of the two donors' logits.

[Prospective replication](experiments/41) reached 340/1024 vs 278
for the best donor and 213 for mean. All seven paired comparisons
passed. Thirteen successes were outside per-token convex interpolation.
These results concern synthetic lookup with the same Pythia pair.

[Replacing all 48 lexical items](experiments/42) reduced the full
score to 219/1024. The strongest donor solved 187 and mean solved 94.
Twelve successes exceeded per-token convex mixing. A matched-margin
menu without the transferred response solved 203.

[SmolLM2 head screening](experiments/43) selected head 168 from
query sensitivity alone. Its deletion increased held-out NLL by
0.372 nats/token vs intact and reduced paired hits from eight to four
out of 128. This tests dependence on the head within its source.

[Transferring this response to Instruct](experiments/44) improved
likelihood but left paired hits at 1/128 vs 11 for base. Even a
label-aware query selector gained no additional paired solutions.
[Targeting diagnostics](experiments/45) on the earlier Pythia data
found positive gains over [position-matched selection](experiments/46)
and substantial missed rescue opportunities.

[Reversing transfer](experiments/47) gave 15/128 vs 14 for base and
five for mean. The NLL improvement was clear, but three rescues and
two losses leave the exact-match difference uncertain.

[Changing delimiters](experiments/48) reversed the strongest donor.
A separate rescue and harm policy solved 146/512 on equals/newline
vs 174 for 31m. In [exploratory cross-fitting](experiments/50), mixed
training improved this format to 241 for the zero-margin gate, still
below 255 for unconditional transfer. A stronger comparator must allow
format-specific selection of the transfer action.

[Selective SmolLM2 transfer](experiments/49) solved 29/256 vs 22
for base, but selected transfer on every query. [Threshold analysis](experiments/53)
found little headroom. On [fresh Pythia format pairs](experiments/51),
mixed training reached 373/1024 vs 368 for a validation-selected
format rule. The difference was inconclusive. [Deferring deletion](experiments/54)
failed the prespecified accuracy tolerance.

[Source-only amplification](experiments/52) changes the interpretation.
With colon/comma it solved 231/512 vs 91 for cross-model transfer.
With equals/newline transfer solved 218 vs 110 for amplification and
152 for mean. Twenty-eight transfer successes exceeded the expanded
interpolation oracle on that format. The preferred recipient depends
on punctuation in this task.

[Format-specific validation](experiments/55) chose the colon-trained
selector on colon/comma and fixed transfer on equals/newline. It
solved 402/1024 vs 350 for fixed format actions. Its advantage over
the mixed selector at 386 was inconclusive. This comparison omitted
the self amplification action.

[Crossed delimiters](experiments/56) yielded 177/512 for learned
receiver selection vs 130 for mean and 166 for self. [Simple confidence](experiments/57)
between self and transfer reached 175. [Applying the lookup gate to prose](experiments/58)
produced 42/1024 exact hits vs 40 for the best raw donor and 39 for
mean, with worse NLL than mean. No general language gain established.

[Four new prose titles](experiments/59) gave 118/4096 for both
14m and self amplification vs 178 for 31m. [Recurring contexts](experiments/60)
did not restore the gain. These results limit the lookup interpretation.

[Direct selection on prose](experiments/61) improved two-token hits to
38/1024 vs 34 for the best individual donor, 33 for equal logits and
37 for calibrated interpolation. The incremental effect over calibrated
interpolation remains unresolved.

[Predicting joint effects](experiments/62) from individual responses
failed to beat a zero interaction forecast in two books. [An exploratory
magnitude fit](experiments/63) reduced MSE on one exposed title. It
cannot determine whether an intervention improves the answer.

[Locked magnitude replication](experiments/64) reduced prediction
MSE by 10.9% and 7.3% on two fresh titles. The adjusted interval
included zero for the second, so the joint rule failed. Neither
title supported a better signed forecast than predicting zero.

[Unseen pairs](experiments/65) showed positive interaction magnitude
rank correlations across three head pairs and two books (0.283–0.431).
[Inspecting only the top quarter](experiments/66) captured 31.8–65.5%
of absolute interaction, with five of six adjusted bounds above
uniform inspection. Neither result predicts a beneficial direction.

[Stronger scale controls](experiments/67) outperformed the partition
forecast in all six cells. The average rank correlations were 0.483
for weighted response size vs 0.355 for the partition forecast.
[Large response](experiments/68) identified larger absolute changes
but worse average first-token log probability changes.

[Sign reversal](experiments/69) did not recover the loss in the
highest-response quartile. Its average symmetric normalization
penalty exceeded that for smaller responses by 0.011 nats.

[Adding a wider recipient](experiments/70) improved 70m from 58 to
109/512 but trailed transfer to 31m at 169. The label-aware query
ceiling rose from 307 to 318. A usable gate must realize such gains
without access to answers.

[Adding a separate override](experiments/71) to the frozen gate
selected the 70m response twice, reducing paired hits from 364 to
363/1024. The [two-action ceiling](experiments/72) was 464 with
answer access. The learned gate missed the additional opportunities.

[Free three-token generation](experiments/73) solved 17/512 pairs.
[Error attribution](experiments/75) found 686 of 854 failures began
outside the candidate column. On a separate two-token test,
[shared-prefix switching](experiments/74) gained seven net pairs
over the incumbent with an inconclusive simultaneous interval.

[Reordering values](experiments/76) improved first-token accuracy
but reduced complete success. [Premature separators](experiments/80)
explained 310 of 346 late errors. With [candidate ranking](experiments/77)
the selector reached 158/512 vs 155 best donor and 170 fixed self.
[Matched random switching](experiments/78) suggests a separate
two-token routing signal that requires independent replication.

[Shared-prefix confirmation](experiments/79) beat matched random
switches but left benefit over the unchanged incumbent uncertain.
[Fixed amplification](experiments/82) solved 355/1,024 constrained
pairs vs 290 best donor and 273 mean logits. Its advantage over
the selector remained uncertain. [Endpoint attribution](experiments/83)
motivated [all-key rotations](experiments/84). Amplification improved
middle-key accuracy but the robust contrast against mean logits
included zero. These findings concern constrained Pythia retrieval.

[Query-level audit](experiments/87) found 53 self successes requiring
an answer absent from both donors and mean. Self missed 140 pairs
recoverable by selecting among those three alternatives with access
to answers. The [follow-up policy](experiments/88) learns rescue
and harm on separate development tables.

[Matched decoding](experiments/86) found a larger Pythia response
gain under candidate ranking than unrestricted greedy matching.
[SmolLM2](experiments/85) did not establish accuracy superiority.
[Calibrated overrides](experiments/88) rescued one query. [Order](experiments/89)
reversed the preferred scoring rule. [SmolLM2 head amplification](experiments/90)
improved log probability conditional on three candidates. Vocabulary
likelihood is evaluated independently in [92](experiments/92).

[Matched scaling](experiments/93) improved SmolLM2 target likelihood
at both fixed multipliers. Paired greedy hits remained 2/256 under
amplification vs zero for base. This leaves generation gains unresolved.

[Ordinary prose](experiments/94) showed no reliable benefit from
head amplification. A [matched copy diagnostic](experiments/95)
found a positive likelihood interaction when the answer was
already present in context. Exact matches changed from 70 to 72/96.

[Misleading cues](experiments/96) reversed the head effect and
increased distractor copies from 51 to 54 of 84. An [unlabeled
plausibility gate](experiments/97) improved balanced likelihood
but failed to recover a single exact misleading suffix. [Phase
98](experiments/98) tests the frozen gate against selected distractors.

[Removing context](experiments/99) damaged valid recall. The earlier
gate was [sensitive to prevalence](experiments/100). [Soft fallback](experiments/101)
improved balanced likelihood vs full input but failed to establish
superiority over unconditional mixing and rescued no misleading hits.

[Matched context controls](experiments/102) left no clear incremental
head advantage. [Base-to-Instruct transfer](experiments/104) produced
no new complete prose suffixes beyond the two donors.

[Prose selection](experiments/105) did not beat intact base on
independent authors. [Resampling](experiments/106) showed unstable
head choice. [Whole-layer components](experiments/107) changed
scores more, with significant harm from the fixed-scale MLP response.

[Amplitude matching](experiments/108) mitigated MLP transfer damage
without beating base. [Directional analysis](experiments/109) found
an uncertain slope and a large finite-step penalty. A [recipient-only
gate](experiments/110) changed no complete suffix hit.

[Adding intact donor features](experiments/111) did not improve
gain prediction. [Even oracle switching](experiments/112) could
not reach a complete suffix in that sample. On fresh windows,
[merging top-four lists](experiments/113) added eight covered
tokens but no complete suffix over base top four.

[Matching list widths](experiments/114) did not establish donor
complementarity. [Free transfer](experiments/115) gained four
valid copies over Instruct but increased false copying. On fresh
windows a [frozen gate](experiments/116) retained 44 valid hits
and reduced false copies from 32 to 28. The adjusted accuracy
test failed. These are constructed repetitions, not open reasoning.

[Independent works](experiments/117/analysis.md) did not reproduce
the earlier valid-copy advantage. See [penalty sensitivity](experiments/118)
and the [matched donor switch](experiments/119) for controls.

[Counterbalanced evidence](experiments/121) tests order effects
against direct candidate scoring. [Phase 122](experiments/122)
deliberately selects difficult alternatives for this control.

[Matched candidate access](experiments/123) and [five-way scoring](experiments/124)
led to a [development-selected head bank](experiments/125).
The [convex routing diagnostic](experiments/126) found no new
feasible winner on either split.

[MLP selection](experiments/127) repeats the five-way test on
new positions. [Functional effects](experiments/128/descriptors.csv)
separate rescues from lost hits. The [reflection screen](experiments/129)
uses cached scores and known labels to assess available opportunities.

[Direct substitution](experiments/131) and [joint effects](experiments/133)
did not establish synergy. The [Pythia gate](experiments/136)
reached [128/192](experiments/137) vs 122 for the best donor on
five-way ranking. Adjusted intervals included zero and [matched
random actions](experiments/138) left the value of learned selection
unresolved. All response paths execute before routing.

[Prospective controls](experiments/139) and a [768-item test](experiments/141)
did not establish learned routing superiority. Top-two gap selection
reached 492 hits descriptively, [linear response scoring](experiments/142)
489, learned routing 481 and the best donor 471. See [subset effects](experiments/143)
and [cue overlap](experiments/144). These are five-way rankings
after all response paths execute.

[Separate authors](experiments/145) yielded 466/768 for gap
selection versus 448 for the best donor and 467 for expanded
scoring. Adjusted uncertainty included zero vs the best donor.
[Two sources into 70M](experiments/148) and [equal path counts](experiments/149)
did not establish a source diversity gain.

[Separate-author replication](experiments/145) and [donor scaling](experiments/148)
showed no joint superiority. On [free continuation](experiments/150),
the gate and 70M each solved 2/192. [Matched five-way choices](experiments/152)
were much easier. [Static response mixing](experiments/154)
failed to beat a learned intact ensemble on held-out log loss.

[Paired context length](experiments/155) did not establish that
longer prompts help MLP transfer. A [short-context attention blend](experiments/158)
lowered NLL by 0.00443 nats/token against learned intact mixing
on 288 items. It missed the three-token EM criterion. See the
[neighbor](experiments/159), [attribution](experiments/161)
and [isolated replication](experiments/162) before interpreting
this effect as specific to a head.

[Changing the response donor](experiments/165) from 14M to 31M
did not establish a gain. [Pooling both](experiments/166) improved
NLL over learned intact mixing in one cohort. On [another set of
works](experiments/167) the interval included zero and both
methods solved the same four continuations. See [source ablations](experiments/168)
and the [temperature-only control](experiments/169).

[Joint attention interventions](experiments/170) and a
[training-selected pair](experiments/172) preserved the same exact
hits as 70M. Across [ten pairs](experiments/173), interaction
magnitude was reproducible across books but benefit was not.

[Position ablations](experiments/174) and [conditional transfer](experiments/175)
did not improve greedy exact match over learned intact mixing.
[Even label-informed switching](experiments/176) between the two
175 paths could recover only three of 288 continuations.

[SmolLM2 MLP responses](experiments/177) increased the development
oracle ceiling. The [learned gate](experiments/179) reproduced the
same two test hits as base versus five for equal averaging. A
[reflected MLP](experiments/181) gained one novel hit and lost one
base hit on separate passages. See [direction controls](experiments/180).

[Matched perturbations](experiments/182) gave inconclusive exact
match differences. A [cross-family bridge](experiments/183) connects
Pythia 14M to SmolLM2 base. Neither [finite](experiments/185) nor
[converged](experiments/187) response mixtures established a gain
over base. [Book sensitivity](experiments/188) documents instability.

On [480 fresh date tables](experiments/198), suppressing Pythia
14M head 6 at the final answer position increased three-token
greedy matches from 23 to 109 of 1440. Only four tables yielded
two or more correct responses. This is a single-model ablation.
[Transferring its response to 70M](experiments/195) produced
zero exact matches in that separate trial.

[Prompt attention routing](experiments/202) improved balanced
three-token EM on lookup and recombined dates, but [changing
the arrow](experiments/203) broke the threshold. A [70M trigger
on 14M](experiments/204) beat both intact models and the equal
mixture without establishing superiority over local routing.
[One isolated QK head](experiments/207) reproduced its own
full-width signals exactly. See [permuted controls](experiments/208).
These findings are limited to synthetic tables and a single family.

[Locked event routing](experiments/212) reached 28.99% balanced
exact match on 480 new date tables. [Full controls](experiments/213)
reused those tables and scored 26.84% for Pythia-14M, 17.64% for
70M and 23.16% for probability averaging. The parser reached
30.07%. A unique contribution from the larger model remains unclear.

[Matched refits](experiments/214) on another 480 tables did not
establish a gain from adding the larger model to the local gate.

[Paired interventions](experiments/217) solved 39 crossed queries
missed by either single intervention and intact Pythia-14M. The
locked gate failed to show a reliable advantage over one intervention.
The [SmolLM2 feasibility probe](experiments/215) used different
training tables and is excluded from these comparisons.

[SmolLM2-135M](experiments/218) reached 91.84% balanced exact
match on the same original tables as phase 217. Pythia routing
could cover only 23 of 225 misses even with label-based selection.
On a [different date format](experiments/220), a Pythia-14M
prompt head controlled a SmolLM2 head. It reached 49.35% vs
47.01% intact and 48.96% always intervening. Both adjusted
intervals for improvement included zero. [Controls](experiments/221)
support prompt discrimination. [Within-task analysis](experiments/222)
found no reliable ability to target rescues.

[Direct risk prediction](experiments/223) did not beat unconditional
amplification on validation. [Splitting the intervention by digit](experiments/224)
on the training rows identified a timing effect. Amplifying only
the last digit retained the same crossed hit count as amplifying
both and recovered nine lookup hits in aggregate.

On [192 new tables](experiments/225), doubling SmolLM2 layer 23
head 0 on the last token reached 52.95% balanced exact match vs
48.70% intact. [Full controls](experiments/226) used these same
tables. The intervention solved 48 queries missed by all three
intact models, probability averaging and majority voting. Its
adjusted gain over intact was 4.25 points [0.61,7.99] across
ten comparisons. A Pythia gate reached 51.74%. This result does
not establish an added benefit from cross-model information.

[Original-format transport](experiments/227) yielded no change in
384 queries. Only one miss was recoverable by changing the final
token alone. Generalization beyond the altered template remains open.

[Matched format tests](experiments/228) tied the fraction of errors
reachable on the last digit to the output separator. On [addition](experiments/229)
the fixed date intervention gained five net answers out of 320,
with inconclusive adjusted intervals. [Automatic selection](experiments/230)
lost four net answers on 128 separate validation queries.
[A derivative audit](experiments/231) found that full suppression
overshot the local loss improvement on training data.

[Addition controls](experiments/233) found no benefit over Instruct
from mixing attention outputs with the base checkpoint. Selecting
eight heads on 96 prompts raised training hits from 37 to 50.
On [320 unseen pairs](experiments/236) the gain shrank to six
hits, with 32 rescues and 26 losses. Random heads gained four.
[Rule transfer](experiments/237) lost one hit on base and
[ten new blocks](experiments/238) improved only half the time.

[Crossing prompts with the same operands](experiments/239) revealed
four rescue-to-harm reversals. [Prompt states](experiments/240)
and [tens confidence](experiments/241) failed to improve routing.
[Cache intervention](experiments/242) changed 14 units predictions
with unchanged tens, but yielded only one net hit. These are
training diagnostics on previously used inputs.

[Separate K/V patches](experiments/243) reproduced six and seven
of those fourteen changes respectively. Neither component met the
dominance criterion.

[Base-to-Instruct cache transfer](experiments/244) gained only one
training hit. On [Python list completions](experiments/245), both
SmolLM2 donors had eight unique hits relative to the other.
[A hand-coded digit inventory rule](experiments/248) selected
52/142 correct held-out answers vs 49 for probability averaging.
The adjusted interval included zero. Pythia showed [substantial
example repetition](experiments/250) on training sort prompts.

### First-digit attention interventions
[Training](experiments/251) selected eight Instruct heads and
raised full exact matches from 27 to 38 of 96. On [fresh four-item
lists](experiments/252), wrong copies fell from 30 to 12 but
exact matches stayed at 10/128 against 12 for probability averaging.
[Pre-generation routing](experiments/253) always chose the same
action on training rows. No cross-model advantage is established.

[Later digit scaling](experiments/254) and [schedule transfer](experiments/255)
raised training hits to 42 and 45 of 96. [Cross-fitted routing](experiments/256)
reached 55 on those same selection rows. [Fresh evaluation](experiments/257)
gave 11/128 vs base 12 and probability mean 8. Only two of eight
[scaled-only opportunities](experiments/258) were recovered.

### Frozen projection import on repeated digits
On [180 untouched prompts](experiments/264), using Instruct
query and output slices inside scaled SmolLM2 base reached
63 exact answers vs 54 base, 49 probability mean and 62 scaled
base alone. The five-comparison criterion failed. Across the
[finite domain](experiments/265), only 34/360 answers requiring
an actual change were correct. No general sorting claim follows.

### Three-token retrieval from four-record tables
[Prompt attention](experiments/268) selected two heads per
frozen Pythia donor. Scaling them by 1.5 during decoding and
averaging probabilities gave [173/320 exact answers](experiments/270)
vs 128 for averaging alone and 92 for the stronger intact donor.
The seven-way confirmation passed. [New words](experiments/271)
failed the adjusted comparison with scaled 70M. The method
[did not replicate in SmolLM2](experiments/273) (73/160 vs
72 mean and 76 random). These are fixed-schema outputs, with
no transfer of hidden states between models.

### What stronger head scaling changes
On [320 new retrieval tables](experiments/281), quadrupling two
attention heads per frozen Pythia donor and averaging probabilities
reached 267 exact three-token outputs vs 127 intact mean and 244
strongest scaled single. Attention and margin rankings tied.
[Only eight](experiments/282) of the 267 were absent from both
amplified singles. The oracle union reached 279. Earlier [rotation
tests](experiments/278) at 1.5 showed sensitivity to record order.

### More records and a third donor
On [400 fresh five-record tables](experiments/286), the
three-head union mixture scored 343 vs 149 intact mean and
308 best amplified single. Averaging the head multipliers
scored 346, so the full superiority criterion failed.
[Only eight](experiments/287) union hits were absent from both
amplified singles. A third donor failed the exploration gate.
On [240 separate four-record tables](experiments/291), raising
the selected multiplier from 1.5 to 4 reduced Pythia 14M hits
from 155 to 74 but improved 31M from 135 to 178 and 70M from
96 to 171. This comparison does not isolate model size.

### Conditional continuation
A [14M prompt-state router](experiments/297) selected a scaled
small donor or larger pair before decoding. On 1,000 new prompts
it scored 226 exact four-word completions vs 207 for the fixed
scaled triple, with an estimated 36% fewer dense FLOPs. A
[copy indicator](experiments/298) reached 232. On [new words](experiments/299)
the router tied the cheaper scaled 14M at 58/500. The [task
audit](experiments/300) found an exact hand-coded solution on
all 2,100 prompts. These tests measure switching on repeated
sequences, with no evidence of general reasoning gains.

### Non-copying continuations (301–310)

[Calendar head selection](experiments/303) yielded three exploratory
rescues. [Held-out length transfer](experiments/305) tied probability
averaging at 68/76. On [numeric progressions](experiments/306)
the transplant scored 43/64 vs 45 intact and 47 averaged.
[Pythia](experiments/308) added no exclusive answer. The
[first error audit](experiments/310) motivates testing local repairs.

[Local transfer](experiments/311) preserved 7/35. [Switching one digit](experiments/312) solved 9 including two exclusive, below Instruct 13. Even the offline single-digit ceiling was 11.

### Conditional output switching (313–316)

[Joint digit switching](experiments/313) solved 10/35 vs 13
for Instruct. On [40 English verbs](experiments/314), the best
switch tied base at 30. [Repeat veto](experiments/315) also
tied base. These are output controls using related checkpoints.
No evidence of a new internal capability follows from the ties.

[Rotating the demonstrations](experiments/316) rescued two Instruct cases, below the registered threshold.

### Head specificity and routing limits (317–320)

[Local sensitivity](experiments/317) selected eight Instruct
heads for one-step attenuation. [Exact pairs](experiments/318)
rose from 23 to 28 of 40 vs 30 for base and 28 for averaging.
[Ten disjoint controls](experiments/319) scored 21–25. Even
[perfect retrospective routing](experiments/320) across 13
paths reached only 30 with zero exclusive hits. Same discovery
lemmas throughout. The 34 reserved verbs remain unused.

[Reversing field order](experiments/321) added just one pair beyond the original intact and mean union. The reversed switch scored 28 vs the original base at 30.

### Two-field geography (322–327)

On [36 discovery countries](experiments/322), SmolLM2 base
scored 7 exact capital and currency pairs. [Pythia](experiments/323)
had none. [Inventory constraints](experiments/324) reached 8,
[full-code search](experiments/325) 11 and [batch contrast](experiments/326)
13 with six losses vs search. Only full-code search qualified.
On [26 reserved countries](experiments/327), search scored 9 vs 6
for either intact and 5 for averaging. One exclusive pair and
no adjusted significance. This gain uses extra decoding work
and a public inventory. No circuit transfer claim.

[GPT-2 and DistilGPT2](experiments/328) added one discovery
pair beyond the five SmolLM2 paths. [Uncached replay](experiments/329)
agreed on 180 sampled tokens. Downloads stay outside Git.
