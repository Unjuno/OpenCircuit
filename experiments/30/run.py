import numpy as np
import sys, runpy, importlib.util
from vocabulary import replace

sys.path.insert(0, "../23")
import tables

generate = tables.crossed


def fresh():
    spec = importlib.util.spec_from_file_location("old_vocab", "../26/vocabulary.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old = np.vstack([tables.data(20), tables.data(22)])
    old = np.vstack([old, mod.replace(generate(26)[:2048], old)])
    return replace(generate(30)[:2560], old)


if __name__ == "__main__":
    tables.crossed = fresh
    runpy.run_path("../23/run.py", run_name="__main__")
