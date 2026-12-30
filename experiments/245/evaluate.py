from lists import np, json, Path
import sys


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    rows = [
        "task,arm,hits,em,unique_outputs,largest_share,"
        + ",".join(f"wrong{i}" for i in range(1, 10))
    ]
    results = []
    for op in ["sort", "reverse"]:
        x = np.loadtxt(op + ".csv", delimiter=",", dtype=int)
        assert x.shape == (48, 36)
        pred = x[:, 9:].reshape(48, 3, 9)
        match = pred == x[:, None, :9]
        h = match.all(2)
        results.append(h)
        for j, k in enumerate(["base", "instruct", "average"]):
            counts = np.unique(pred[:, j], axis=0, return_counts=True)[1]
            errors = np.bincount(match[~h[:, j], j].argmin(1), minlength=9)
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            op,
                            k,
                            h[:, j].sum(),
                            h[:, j].mean(),
                            len(counts),
                            counts.max() / 48,
                            *errors,
                        ],
                    )
                )
            )
    a, b, c = np.vstack(results).T
    union = a | b
    d = (union.astype(int) - c).reshape(2, 48).mean(0)
    ci = np.quantile(
        d[np.random.default_rng(24502).integers(48, size=(20000, 48))].mean(1),
        [0.025, 0.975],
    )
    out = dict(
        hits=[int(h.sum()) for h in (a, b, c)],
        base_only=int((a & ~b).sum()),
        instruct_only=int((b & ~a).sum()),
        oracle=int(union.sum()),
        average_only=int((c & ~union).sum()),
        oracle_gain_ci=ci.tolist(),
        route=bool(
            (a & ~b).sum() >= 4 and (b & ~a).sum() >= 4 and union.sum() >= c.sum() + 4
        ),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
