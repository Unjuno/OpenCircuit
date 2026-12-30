Use phase 70 models and the three compact splits from 199.
Run python -m unittest, python run.py and python evaluate.py
here. Regenerate lock.json using python fit.py before run.py
in a scratch checkout. Use evaluate.py --save there to regenerate
reports. Cache resumes under /tmp with one writer. Columns 9 to
80 zero-based are gate features. Final columns record the 70M
and equal rollouts, decision and live token.
