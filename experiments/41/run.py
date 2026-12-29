import sys, runpy

sys.path.insert(0, "../39")
import samples

original = samples.fresh


def checked(generate, seeds):
    return original(generate, [3901, 3902, *seeds])[1024:]


samples.fresh = checked
runpy.run_path("../39/run.py", run_name="__main__")
