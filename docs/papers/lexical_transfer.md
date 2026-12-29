# When does a frozen-model router improve paired retrieval?

Working research note · OpenCircuit phases 20–31

## Question and scope

Can a small decision model identify when an extra output correction
helps a frozen donor pair? A second question concerns the mechanism
of a gain. A selector can exploit punctuation, token priors or
differences between tables. Only the last requires the selector to
distinguish individual tables with the same format. We designed
controls that separate these possibilities.

This note is exploratory. It condenses a sequence of tests chosen in
response to preceding results. Family-wise adjustments apply within
each registered comparison set. No global significance level is claimed.

## Experiment

The Pythia 14m and 31m checkpoints share a tokenizer. We hold their
parameters fixed. For each synthetic table of three key-value pairs,
we independently ask for the first and last value. Each value consists
of two tokens. A hit requires four exact token matches, two per query.
A deterministic policy returning one fixed answer for both queries
cannot succeed. This task does not measure full language understanding.

For the corrected mean, estimate the receiver's average logits on
a separate calibration set. Subtract a quarter of the centered estimate,
scaled to the vocabulary standard deviation of the average final MLP
ablation effect. The direction comes from native logits. The ablation
sets the scale. A gain cannot, by itself, establish reuse of a semantic
MLP circuit. The same correction applies to either donor.

For each candidate, logistic regression on the concatenated final
prompt states estimates two-token correctness. Its calibration labels
come from actual candidate executions. The deployed rule never uses
the correct answer. The default action uses corrected mean for comma
and corrected 31m for newline. An override requires predicted advantage
above 0.05. Both donors have already run, so even a single-donor output
choice is computationally different from running that donor alone.

## Results

Each column below counts paired hits on 256 tables × four formats.
Use the table as the resampling unit. Do not pool the columns as
independent model replications.

| Policy | [25](../../experiments/25/results.csv) | [26](../../experiments/26/results.csv) | [30](../../experiments/30/results.csv) |
|---|---:|---:|---:|
| Best raw donor in hindsight | 229 | 276 | 48 |
| Mean logits | 263 | 332 | 50 |
| Fixed corrected mean | 342 | 423 | 67 |
| Separator default | 372 | 443 | 66 |
| Frozen hybrid | 393 | 430 | 61 |

The frozen hybrid's margin over raw mean remained positive in these
three samples. Its advantage over the separator default fell from
21 to −13 and −5. In phase 25 the simultaneous interval against the
separator barely excluded zero. The comparison to the original
router did not. A significant result within one comparison family
does not imply that all registered criteria passed.

## Mechanism checks

1. **Table identity.** Reassign complete vectors of decisions across
   tables so format and query position are unchanged. On the first two
   sets the expected totals are 359.20 and 419.84. Observed decisions
   yielded 393 and 430 respectively. Only the former cleared the
   [permutation criterion](../../experiments/28/analysis.md).
2. **Shift in decision scores.** Estimate mean shifts without target
   labels on 64 separate tables. The [prospective test](../../experiments/30)
   gained six over the hybrid but tied fixed corrected mean. This does
   not establish robust adaptation.
3. **Key vs value vocabulary.** In [phase 31](../../experiments/31),
   change keys or answer words while holding table identity fixed.
   Corrected mean fell from 53 to 3 out of 128 with number-word keys
   alone and from 53 to 50 with answer replacements alone. The difference
   of effects was −36.72 points with simultaneous interval [−48.44, −25.00].
   This test used one delimiter pattern and specific token lists.

## Limitations and reproducibility

The artificial prompts are newly generated. Individual words, styles
and retrieval conventions can be familiar from pretraining. The same
fit set is reused across lexical shifts. Variation across head refits
cannot estimate uncertainty across model families. These outcomes do
not establish scaling with donor count, reduced generation cost or
stronger open-ended reasoning. The paper-level question remains open
until the candidate contribution is distinguished from formatting and
simple logit corrections on independent model families and tasks.

See the [reproduction ledger](../../REPRODUCE.md). The model family is
described by [Biderman et al., 2023](https://proceedings.mlr.press/v202/biderman23a.html).
The paired retrieval experiments here concern intervention and routing.
We make no priority claim for logit correction, ablation or gating.
