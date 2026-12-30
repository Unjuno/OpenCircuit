"""Use the phase 23 scoring pipeline on fresh tables only."""

import sys, runpy

sys.path.insert(0, "../23")
import tables

generate = tables.crossed


def fresh():
    rows = generate(25)[:2048]

    def signatures(x):
        return {
            tuple(sorted(map(tuple, r.reshape(3, 3))))
            for r in x[::8, [0, 2, 3, 5, 7, 8, 10, 12, 13]]
        }

    assert signatures(rows).isdisjoint(signatures(generate(23)))
    return rows


tables.crossed = fresh
runpy.run_path("../23/run.py", run_name="__main__")
