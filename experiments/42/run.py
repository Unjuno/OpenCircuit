from vocabulary import shift
import sys, runpy

sys.path.insert(0, "../39")
import samples

original = samples.fresh


def checked(generate, seeds):
    return shift(original(generate, [3901, 3902, 4101, 4102, *seeds])[2048:])


samples.fresh = checked
runpy.run_path("../39/run.py", run_name="__main__")
