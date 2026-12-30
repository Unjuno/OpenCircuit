# Reproduce

Use a clean copy because several scripts overwrite recorded results. From repository root, Python 3.12 on CPU:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python verify.py

Run commands from the indicated experiment directory. Historical snapshots intentionally retain their own dependencies. Timing and floating point results can vary. The phase folders contain source and tabular evidence. Large generated NumPy arrays, model checkpoints, and private environment logs are excluded. Regenerate arrays before running any analysis that reads them.

| Folder under experiments | Commands in order |
|---|---|
| 01 | Install torch and pandas separately. Run python layer_test.py then python layer_next.py. Restored original code with local paths and CSV exports with the preview index removed. Historical results, no fresh PyTorch run. |
| 02-05 | python phase2_composition.py then python phase3_auto_descriptor.py then python phase4_synergy.py. Included phase 2–4 data are new default reruns. For 05 use README_phase5.md. |
| 06 | Follow README.md for both conditions, then run summarize.py and verify.py. |
| 07 | In s7 and hard separately run python experiment.py then python analyze.py. See stage7_readme.txt. Undefined rescue rates mean there were no eligible errors. |
| 08 | python run.py then python internal.py then python allreport.py |
| 09 | python experiment.py then python control.py then python report.py and python controlreport.py |
| 10 | Follow the full training sequence in README.md starting with python run.py. The compact NPZ instructions refer to the original standalone archive. This Git checkout regenerates NPZ files locally. |

No external model downloads needed for phases 01–10. The phase 10 summary is independently checked below by verify.py using published counts. Training and selection splits, branch definitions and limitations are documented in the individual folders.

For phase 11 use the [separate public model instructions](experiments/11/reproduction.md).
For phase 12 follow [these steps](experiments/12/reproduction.md).

For phases [13](experiments/13/reproduction.md), [14](experiments/14/reproduction.md)
and [15](experiments/15/reproduction.md), follow each guide.
Without model downloads, run `python scripts/verify_screens.py` from
root and `python run.py` from experiments/16.

For [phase 17](experiments/17/reproduction.md) use the phase-specific
guide. Run `python run.py` from experiments/18 to recount step attribution.
For phase 19 see [the decomposition guide](experiments/19/reproduction.md).
Phase 20 uses [synthetic paired retrieval](experiments/20/reproduction.md).
See [phase 21](experiments/21/reproduction.md) for fresh table replication.
For transfer across vocabularies see [phase 22](experiments/22/reproduction.md).
For [23](experiments/23/reproduction.md) and [24](experiments/24) use the linked instructions.
Keep phase 23 states locally for [phase 25](experiments/25/reproduction.md).
See [phase 26](experiments/26/reproduction.md) for disjoint vocabulary testing.

For [28](experiments/28) use only the published decisions. For
[29](experiments/29) retain the local states of phases 23, 25 and 26.
Use the [phase 30 guide](experiments/30) for fourth vocabulary testing.
For [phase 31](experiments/31), use the same donor files as phase 23.
For [phase 27](experiments/27/reproduction.md) fetch both SmolLM2 checkpoints separately.
For [phase 32](experiments/32) use phase 23 inputs.

For [33](experiments/33), [34](experiments/34), [35](experiments/35),
[36](experiments/36) and [37](experiments/37), run from the numbered
directory with the phase 11 Pythia files. No books required.
Keep phase 37 features locally to [run phase 38](experiments/38).
See [phase 39](experiments/39/reproduction.md) and [phase 40](experiments/40/reproduction.md) for independent CSV checks and model replay.
[Phase 41 prospective replication](experiments/41/reproduction.md)
[Phase 42 lexical shift](experiments/42/reproduction.md)
[Phase 43 head selection](experiments/43/reproduction.md)
[44 transfer](experiments/44/reproduction.md) · [45 targeting](experiments/45/reproduction.md) · [46 position control](experiments/46/reproduction.md)
[47 reverse transfer](experiments/47/reproduction.md)
[48 format shift](experiments/48/reproduction.md) · [50 diagnostic](experiments/50/reproduction.md)
[49 abstention](experiments/49/reproduction.md) · [51 paired replication](experiments/51/reproduction.md) · [53 margin sweep](experiments/53/reproduction.md) · [54 intervention timing](experiments/54/reproduction.md)
[52 amplification controls](experiments/52/reproduction.md)
[55 validation selection](experiments/55/reproduction.md)
[56 crossed gate](experiments/56/reproduction.md) · [57 confidence](experiments/57/reproduction.md) · [58 prose](experiments/58/reproduction.md)
[59 prose replication](experiments/59/reproduction.md) · [60 recurrence](experiments/60/reproduction.md)
[61 calibrated prose search](experiments/61/reproduction.md)
[62 joint prediction](experiments/62/reproduction.md) · [63 magnitude replay](experiments/63)
[64 magnitude replication](experiments/64/reproduction.md)
[65 rank tests](experiments/65/reproduction.md) · [66 budget replay](experiments/66)
[67 scale products](experiments/67/reproduction.md) · [68 targeting](experiments/68)
[69 sign reversal](experiments/69/reproduction.md)
[70 third recipient](experiments/70/reproduction.md)
[71 incremental override](experiments/71/reproduction.md) · [72 gate diagnostics](experiments/72/reproduction.md)

For phases 73–78 run python evaluate.py within each directory to
recount tracked outputs once available. Phases 75 and 78 use earlier
audits. The other four require local donors for fresh inference.
Follow the phase README, using one writer per run.

Run python scripts/retrieval_cost.py to check cost.json for the
Pythia sweeps in 73–84. These are analytical full-run budgets,
including all candidate, masked and audit passes, independent of
cache hits and completion status. Count a multiply-add as two FLOPs,
12h² dense weights per layer and 4L²h attention operations per layer
for sequence length L and width h. Include vocabulary projection at
scored positions. Exclude softmax, norms, activation functions,
selector arithmetic, table generation and statistical analysis.
Repeated model calls share parameters. Post hoc recounts have zero
donor calls. Runtime in environment.json may include CPU contention.

Phases 85–93 include directory-specific instructions. From each
directory run python evaluate.py to recount tracked outputs.
Phase 88 requires scikit-learn and OPENBLAS_NUM_THREADS=1 for
its policy. The elapsed times for 85 and 88 cover cache resumption
only. Their full analytical budgets appear in the phase READMEs.
