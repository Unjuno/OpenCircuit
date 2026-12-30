Stage the frozen 14M and 70M checkpoints from phase 70 and run
python -m unittest, python run.py and python evaluate.py here.
Regenerate reports with evaluate.py --save in a scratch checkout.
Use one writer to resume batches under /tmp. Phase 191 also
uses the 190 training cache for paired replay. Run mapping.py
in 191 to regenerate the numeric first-token lookup.
