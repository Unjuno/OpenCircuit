# Incremental amplification above context controls

Use phase 94 model and text downloads. Run python -m unittest,
python run.py and python evaluate.py --save. Recount with python
evaluate.py. Restart one inference writer to resume. Each segment
supplies one valid and four misleading prompts. The first audit
column scores the displayed continuation. Each of full, short,
equal mixture, self and adjacent then records three log probabilities
and one exact hit. Full and short log probabilities are promoted
to float64 before mixing. All paths are measured before selection.
Only the highest scoring distractor enters evaluation. Changes
in results.csv are relative to full. The eight books recur from
earlier phases, while token positions are new.

Each of 320 rows costs five calls to one frozen 134,515,008
parameter donor, lengths 9, 12, 22, 22 and 22, three projected
positions per call. Approximately 6.22 matrix TFLOPs by phase 94
accounting. No training or new weights.
