Keep the phase 225 snapshot and local SmolLM2 checkpoint. Run
python -m unittest, python run.py and python evaluate.py from here.
Regenerate reports with evaluate.py --save only in scratch.
Single-writer extraction resumes by 32-query batch in /tmp.

Run python ceiling.py for the post hoc eligibility check. Use
--save only in scratch to regenerate ceiling.json.
