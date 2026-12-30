import csv, time, json, importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("phase25", "../25/evaluate.py")
phase25 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(phase25)
policy, override, fallback, audit = (
    phase25.policy,
    phase25.override,
    phase25.fallback,
    phase25.audit,
)


def adjust(reference, target, by_position):
    axis = (0,) if by_position else (0, 1)
    shift = target[:512].reshape(64, 8, 4).mean(axis=axis) - reference.reshape(
        64, 8, 4
    ).mean(axis=axis)
    return (target[512:].reshape(-1, 8, 4) - shift).reshape(-1, 4)


def scores(folders):
    x = np.vstack(
        [np.load("../23/states.npz")["x"][:2048]]
        + [np.load(d + "/states.npz")["x"] for d in folders]
    )
    runs, it = policy.train(x, audit("../23")[:1536])
    p = runs.mean(0)
    return it, p[:512], np.split(p[512:], len(folders))


def decide(ref, target):
    return dict(
        separator=fallback(len(target) - 512),
        original=override(target[512:], 0.05),
        global_shift=override(adjust(ref, target, False), 0.05),
        local_shift=override(adjust(ref, target, True), 0.05),
    )


def main():
    start = time.monotonic()
    folders = ["../25", "../26"]
    it, ref, targets = scores(folders)
    deltas = []
    with open("results.csv", "w") as out:
        w = csv.writer(out)
        w.writerow(
            [
                "phase",
                "method",
                "colon_comma",
                "colon_newline",
                "equals_comma",
                "equals_newline",
                "total",
                "overrides",
                "rescued_vs_original",
                "lost_vs_original",
            ]
        )
        for folder, p in zip(folders, targets):
            choices = decide(ref, p)
            old = np.genfromtxt(
                folder + "/choices.csv", names=True, delimiter=",", dtype=int
            )["hybrid"][512:]
            assert np.array_equal(choices["original"], old)
            name = folder[-2:]
            np.savetxt(
                "choices" + name + ".csv",
                np.column_stack(list(choices.values())),
                header=",".join(choices),
                comments="",
                fmt="%d",
                delimiter=",",
            )
            test = audit(folder)[512:]
            original = policy.paired(test, old)
            for k, q in choices.items():
                h = policy.paired(test, q)
                w.writerow(
                    [
                        name,
                        k,
                        *h.sum(0),
                        h.sum(),
                        (q != choices["separator"]).sum(),
                        (h & ~original).sum(),
                        (~h & original).sum(),
                    ]
                )
                if k == "local_shift":
                    deltas.append(int(h.sum() - original.sum()))
    Path("summary.json").write_text(
        json.dumps(
            dict(
                deltas=deltas,
                promising=deltas[0] >= 0 and deltas[1] > 0,
                iterations=it,
                seconds=time.monotonic() - start,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
