# Phase 6: frozen Transformer structure search

## Reproduce

Python 3.12.16, NumPy 2.3.5, scipy 1.17.0, scikit-learn 1.8.0.
CPU AMD EPYC 9V74 (reported 2596 MHz, actual clock not instrumented);
OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. No GPU. Float32 Transformer,
float64 rank features. Source and selector batches 64 and 32 respectively.
From this directory:

```sh
OPENBLAS_NUM_THREADS=1 python phase6_compare.py > phase6_results.log
OPENBLAS_NUM_THREADS=1 python phase6_compare.py --frozen --seeds 311 312 313 314 315 316 317 318 319 320 --output phase6_frozen.jsonl > phase6_frozen.log
python summarize.py
python verify.py
```

## Design

Data: sklearn load_digits, fixed stratified split seed 2027, noise SD 0.35
then clipped to [0,1]. Image counts train 898, calibration/descriptor 269,
historical ranking labels 180, target architecture selection 180, final
test 270. Disjoint images by partition, reused across model seeds, so not
20 independent test datasets. Each bank trains a 3-block Transformer
hidden 32, FF 48, sequence length 5, one attention head, 22,506 parameters
(7,168 per block), then specializes 3 copies of its base. Base training 220
steps, specialization 140 steps per donor. Normal condition trains all
weights during specialization; fixed-endpoints condition leaves embeddings
and output head at common ancestor values. Both freeze ALL donor weights
during architecture search. SHA256 checks across optimization and final
evaluation: all unchanged. Target seeds 301–310 and 311–320; ranking
trained separately in both conditions using source seeds 201–210.
Reference chosen from calibration native performance. All candidates use
that reference's embedding and head; slot j chooses one of four blocks at
depth j. 60 mixed paths, excludes homogeneous 4 paths. No cross-depth or
independently pretrained sources tested. No adapters inserted. Native
donor test maximum is the conservative benchmark, not the calibration
reference. The benchmark uses retrospective test maximum, not attainable
selection information. Choices for all search methods are fixed before
evaluation on test. Test oracle is post-hoc only.

- Random: 12 distinct uniform candidates, validation acc then loss.
- Evolution: four random starting candidates, mutate one slot of top3
  observed paths, 12 total unique scored. Same exact evaluation budget.
- Differentiable: logits shape 3x4, softmax output mixture per block, Adam
  24 steps (also compare 6), batch32, cross-entropy, annealed temperature,
  then discrete top1 or exact validation reranking of top12. The returned
  final model never mixes activations. Backward computes full weight
  gradients but discards them (implementation cost counted). Top1 cost
  excludes optional reranking.
- Pairwise learned ranker: stage-specific functional descriptors from
  calibration activations (PCA+ridge residual dynamics); per-candidate
  summary stats of descriptor margins, single/pair/triple interactions,
  native correct/wrong groups, predicted rescue/harm. No candidate's actual
  mixed-model inference at target ranking stage. Across prior model banks,
  weighted pairwise logistic regression on feature differences against
  historical candidate accuracy differences; ties dropped, 160 coefficients.
  Top1 or validate top12. Per bank preprocessing fits 148,992 ridge
  coefficients (12 each of 129x64 and 65x64) plus four PCA means/bases
  (41,600 stored scalars), feature standardization, etc. These are NOT
  160 ranker weights, nor changes to Transformer weights.
- Exhaustive validation: diagnostic, evaluates all 60 with prefix caching;
  separate diagnostic exhaustive test oracle. Not a member of four methods.

## Outputs and timing

JSONL includes teacher training cost, model bank seeds, source accuracies,
test oracle, candidate paths, per-choice gain, validation accuracy, paired
bootstrap intervals (2000 resamples of identical test image pairs, conditional
on fixed selected candidate and retrospectively best donor; not corrected for
multiple comparisons or source selection), selection costs and count of
unique full candidate validation evaluations. Summary JSON groups 10 seeds
per condition and combined 20. Strict wins use >1e-9. Gradient check uses
central finite differences on three selector entries, eps .002 and
temperature .8, tolerance 1e-4.

Source training/reference selection common cost recorded separately. Online
ranker cost includes per-bank descriptor preparation (including SVD and
ridge fits), ranking feature computation, optional reranking. Ranker's
one-time 10-bank teacher training includes source training, descriptors,
all actual historical labels and classifier fitting. Online random/evolution
and differentiable costs exclude descriptor construction, which is not
needed by them. Evaluation timing excluded from search costs (test oracle is
extra diagnostic, and test inference is shared across methods). For totals
add common source cost and one-time teacher cost if ranking is used. Reported
wall times include all operations in respective measured interval; can vary.
Block-matmul proxy FLOPs count attention projections, QK and AV, FFN:
74880/block-example forward, twice that backward (full weight gradient
implementation). Does not count embedding/head, normalization, softmax,
activation, scalar update, SVD, surrogate arithmetic, logistic fit etc.;
not a measurement of all hardware operations. Wall time provides inclusive
cost for the monitored intervals. Exhaustive validation amortizes prefix
calculation; its runtime therefore not 5x random-12. Counts and wall times
stored in JSONL. Rank features use calibration/selection labels, not test.
Teacher ranker and selector trained using supervision, not pure unsupervised
weight-only prediction. No hyperparameter tuning on test.
