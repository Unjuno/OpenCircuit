# 174 · Can earlier positions change transfer?

    python verify.py
    cat experiments/173/analysis.md
    cat experiments/171/run.py

Register a comparison of removing 14M heads on earlier positions
only, last only and all positions. On phase 150 development data
measure the additional signed benefit on 70M and compare to intact
mixing. Test masking boundaries and invariance to earlier masking
at sequence length one. Lock any selection before scoring at .04
per twelfth on 134 books, checking all previous windows including
170 and 172. Require paired adjusted book intervals, greedy EM,
novel hits and hash verification. If earlier positions fail, move
to conditional abstention with separate calibration and validation.
Update PR 1 and continue past this checkpoint.
