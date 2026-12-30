# Magnitude-only regression

[Protocol](hypothesis.md) · [Analysis](analysis.md)

Run python run.py then python evaluate.py --save from this folder
with NumPy and SciPy. Recount with python evaluate.py. Use the tracked
phase 62 CSV. No donor inference or updates. Fit two coefficients
by least squares on 512 examples. Dense design products for normal
equations would be about 6,144 FLOPs. This is a scale estimate only,
as the implementation calls the NumPy least-squares solver.
