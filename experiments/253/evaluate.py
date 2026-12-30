from lists import np, json, Path
import sys


def predict(k, y, tr, te):
    mean = y[tr].mean(0)
    beta = np.linalg.solve(k[np.ix_(tr, tr)] + 0.1 * np.eye(len(tr)), y[tr] - mean)
    return mean + k[np.ix_(te, tr)] @ beta


def choose(scores):
    return np.column_stack(
        [np.zeros(len(scores)), scores[:, ::2] - scores[:, 1::2]]
    ).argmax(1)


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"][1]
    )
    k = np.loadtxt("kernel.csv", delimiter=",")
    np.testing.assert_allclose(k.diagonal(), 1)
    assert np.linalg.eigvalsh(k).min() > -1e-7
    x = np.vstack(
        [
            np.loadtxt("../251/screen_" + op + ".csv", delimiter=",", dtype=int)
            for op in ("sort", "reverse")
        ]
    )
    h = (x[:, 10:].reshape(96, 5, 8) == x[:, None, 1:9]).all(2) & (
        x[:, 9:10] == x[:, 0:1]
    )
    h = h[:, [0, 1, 4]]
    y = np.column_stack(
        [v for a in h.T[1:] for v in (a & ~h[:, 0], ~a & h[:, 0])]
    ).astype(float)
    i = np.arange(96)
    pred = np.empty_like(y)
    task = np.empty_like(y)
    for fold in range(6):
        mask = i % 48 // 8 == fold
        tr, te = i[~mask], i[mask]
        pred[te] = predict(k, y, tr, te)
        for op in (0, 1):
            task[mask & (i // 48 == op)] = y[~mask & (i // 48 == op)].mean(0)
    methods = dict(
        intact=i * 0,
        joint=i * 0 + 1,
        random=i * 0 + 2,
        task=choose(task),
        state=choose(pred),
        oracle=h.argmax(1),
    )
    rows = ["method,hits,rescue,harm,intact,joint,random"]
    counts = {}
    for name, a in methods.items():
        hits = h[i, a]
        counts[name] = int(hits.sum())
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        hits.sum(),
                        (hits & ~h[:, 0]).sum(),
                        (~hits & h[:, 0]).sum(),
                        *np.bincount(a, minlength=3),
                    ],
                )
            )
        )
    passed = (
        counts["state"] >= 2 + max(counts["joint"], counts["task"])
        and counts["state"] > counts["intact"]
    )
    for f, s in {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(
            dict(
                passed=passed,
                raw_score_mse=((pred - y) ** 2).mean(0).round(10).tolist(),
                task_mse=((task - y) ** 2).mean(0).round(10).tolist(),
            ),
            indent=2,
        ),
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, sep="\n")


if __name__ == "__main__":
    main()
