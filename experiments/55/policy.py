from pathlib import Path
import numpy as np
import json, time, runpy


def menus(scores):
    wins = scores.reshape(2, -1, 2, 7).all(2).sum(1)
    return wins[:, :5].argmax(1), wins.argmax(1), wins


def main():
    start = time.monotonic()
    prev = runpy.run_path("../38/evaluate.py")
    cross = runpy.run_path("../50/run.py")
    a, b, v, _ = next(cross["folds"](50))
    a, b, v = map(cross["queries"], [a, b, v])
    h = np.loadtxt("../48/audit.csv", delimiter=",", skiprows=641, dtype=int)[
        :, :5
    ].astype(bool)
    x = np.load("../48/features.npz")["x"][640:, :10]
    test = np.load("features.npz")["x"][640:, :10]
    assert test.shape == (2048, 10)
    actions = [np.full(len(v) + len(test), i) for i in range(5)]
    steps = 0
    for rows in (a, b):
        p, it = prev["train"](np.vstack([x[rows], x[v], test]), h[rows], 10)
        steps += it
        actions.append(prev["gate"].choose(p.mean(0), 4, 0))
    choices = np.column_stack(actions)
    fixed, best, wins = menus(h[v[:, None], choices[: len(v)]])
    test_actions = choices[len(v) :]

    def select(ids):
        return test_actions[np.arange(2048), np.repeat(ids, 1024)]

    out = np.column_stack(
        [test_actions[:, 5:], select(fixed), select(best), select([5, 4])]
    )
    np.savetxt(
        "choices.csv",
        out,
        delimiter=",",
        fmt="%d",
        header="colon,mixed,fixed,selected,hybrid",
        comments="",
    )
    Path("fit.json").write_text(
        json.dumps(
            dict(
                fixed=fixed.tolist(),
                selected=best.tolist(),
                validation=wins.tolist(),
                steps=steps,
                seconds=time.monotonic() - start,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
