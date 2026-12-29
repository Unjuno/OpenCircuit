import csv, json, time, importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location("previous", "../38/evaluate.py")
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
gate = prev.gate


def policies(x, h):
    locked = json.load(open("../38/summary.json"))["info"]
    cuts = json.load(open("config.yaml"))["thresholds"]
    q = {
        name: np.full(len(x) - 640, i) for i, name in enumerate(["14m", "31m", "mean"])
    }
    meta = {}
    for width, arm, names in [
        (8, 4, ["native", "action_only"]),
        (10, 4, ["feature_only", "full"]),
        (10, 5, [None, "control"]),
    ]:
        # Never pass head 13 features to control, or vice versa.
        design = np.column_stack([x[:, :8], x[:, 2 * arm : 2 * arm + 2]])
        targets = h[:, [0, 1, 2, 3, arm]]
        runs, it = prev.train(design, targets, width)
        meta[f"iterations_{width}_{arm}"] = it
        p = runs.mean(0)
        for name, alt in zip(names, [3, 4]):
            if name is None:
                continue
            cut = gate.tune(p[:128], targets[512:], alt, cuts)
            if name != "control":
                assert cut == locked[name]["cut"]
            decisions = gate.choose(p[128:], alt, cut)
            q[name] = np.where(decisions == 4, arm, decisions)
            meta[name] = dict(cut=cut)
    return q, meta


def summarize(test, q, meta):
    y = {name: gate.paired(test, a) for name, a in q.items()}
    base = y["14m"]
    novel = ~(base | y["31m"] | y["mean"])
    idx = np.random.default_rng(39).integers(1024, size=(20000, 1024), dtype=np.int16)
    ci = {}
    with open("results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "paired",
                "chunk1",
                "chunk2",
                "rescues",
                "harms",
                "exclusive",
                "changed_queries",
                "effect_queries",
                "required_effect",
                "required_vs_other_head",
            ]
        )
        for name, a in q.items():
            hit = y[name]
            arm = 5 if name == "control" else 4
            unavailable = ~test[:, :4].any(1).reshape(-1, 2).all(1)
            other = ~test[:, [0, 1, 2, 3, 9 - arm]].any(1).reshape(-1, 2).all(1)
            w.writerow(
                [
                    name,
                    hit.sum(),
                    hit[:512].sum(),
                    hit[512:].sum(),
                    (hit & ~base).sum(),
                    (~hit & base).sum(),
                    (hit & novel).sum(),
                    (a != 0).sum(),
                    (a == arm).sum(),
                    (hit & unavailable).sum(),
                    (hit & other).sum(),
                ]
            )
            if name != "full":
                d = y["full"].astype(np.int8) - hit
                ci[name] = np.quantile(
                    d[idx].mean(1), [0.025 / 7, 1 - 0.025 / 7]
                ).tolist()
    meta.update(
        intervals=ci,
        passed=bool(
            (y["full"] & unavailable).any() and min(v[0] for v in ci.values()) > 0
        ),
    )
    return meta


def main():
    start = time.monotonic()
    x = np.load("features.npz")["x"]
    h = np.loadtxt(
        "audit.csv", delimiter=",", skiprows=1, max_rows=640, dtype=int
    ).astype(bool)
    assert np.array_equal(
        h[:, :5],
        np.loadtxt(
            "../37/audit.csv", delimiter=",", skiprows=1, max_rows=640, dtype=int
        ),
    )
    assert x.shape == (2688, 12)
    q, meta = policies(x, h)
    np.savetxt(
        "choices.csv",
        np.column_stack(list(q.values())),
        fmt="%d",
        delimiter=",",
        header=",".join(q),
        comments="",
    )
    test = np.loadtxt("audit.csv", delimiter=",", skiprows=641, dtype=int).astype(bool)
    summary = summarize(test, q, meta)
    summary["seconds"] = time.monotonic() - start
    Path("summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
