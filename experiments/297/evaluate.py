from pathlib import Path
import numpy as np, json, sys
from math import comb


def metric(y, s):
    diff = s[y, None] - s[~y][None, :]
    return dict(
        auc=float(((diff > 0) + 0.5 * (diff == 0)).mean()),
        ap=float(np.mean([y[s >= v].mean() for v in s[y]])),
        brier=float(np.mean((s - y) ** 2)),
    )


def read(root):
    x = np.loadtxt(root / "tables.csv", delimiter=",", dtype=int)
    p = np.loadtxt(root / "generated.csv", delimiter=",", dtype=int).reshape(
        len(x), 10, 4
    )
    h = (p == x[:, None, 12:]).all(2)
    a, b = h[:, 8], h[:, 5]
    slot = (x[:, :10] == x[:, 10, None]).argmax(1)
    return p, h, slot, np.column_stack([b & ~a, a & ~b])


def main():
    for prefix in ["fit_", "chosen_", ""]:
        env = json.loads(Path(prefix + "environment.json").read_text())
        assert (
            env["updated"] == 0
            and env["frozen"]
            == json.loads(Path("../70/environment.json").read_text())["frozen"]
        )
    _, _, sl, y = read(Path("../293"))
    k = np.loadtxt("../296/kernel.csv", delimiter=",")
    cross = np.loadtxt("cross.csv", delimiter=",")
    beta = np.linalg.solve(k + 0.3 * np.eye(len(k)), y - y.mean(0))
    scores = np.loadtxt("scores.csv", delimiter=",")
    np.testing.assert_allclose(
        scores, np.clip(cross @ beta + y.mean(0), 0, 1), atol=1e-8
    )
    sw = scores[:, 0] > scores[:, 1]
    p, h, slot, target = read(Path("."))
    chosen = np.loadtxt("chosen.csv", delimiter=",", dtype=int)
    np.testing.assert_equal(chosen, p[np.arange(len(p)), np.where(sw, 5, 8)])
    state = np.where(sw, h[:, 5], h[:, 8])
    rates = np.array([y[sl == i].mean(0) for i in range(5)])[slot]
    offset = np.where(rates[:, 0] > rates[:, 1], h[:, 5], h[:, 8])
    draws = np.random.default_rng(297).integers(len(h), size=(20000, len(h)))
    stats = dict(
        rescue=metric(target[:, 0], scores[:, 0]),
        harm=metric(target[:, 1], scores[:, 1]),
        switches=int(sw.sum()),
        oracle=int((h[:, 5] | h[:, 8]).sum()),
    )
    rows = [
        "arm,hits,state_wins,state_losses,p,delta_low,delta_high,slot0,slot1,slot2,slot3,slot4"
    ]
    probs = []
    names = "14 31 70 pair triple scaled14 scaled31 scaled70 scaled_pair scaled_triple offset state".split()
    for name, v in zip(names, [*h.T, offset, state]):
        d = state.astype(int) - v
        n = int((d != 0).sum())
        w = int((d > 0).sum())
        prob = sum(comb(n, r) for r in range(w, n + 1)) / 2**n
        if name != "state":
            probs.append(prob)
        ci = np.quantile(d[draws].mean(1), [0.025, 0.975])
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        v.sum(),
                        w,
                        n - w,
                        prob,
                        *ci,
                        *[v[slot == i].sum() for i in range(5)],
                    ],
                )
            )
        )
    delta = (state.astype(int) - h[:, 9]).reshape(10, 100).mean(1)
    w = np.array([128, 256, 512])
    paths = 2 * (15 * 72 * w * w + 4 * 50304 * w)
    total = int(
        len(h) * (2 * 12 * 72 * 128**2 + 2 * 128 * 2)
        + sw.sum() * paths[0]
        + (~sw).sum() * paths[1:].sum()
    )
    static = int(len(h) * paths.sum())
    stats.update(
        passed=bool(
            probs[9] <= 0.05 and state.sum() > h[:, 9].sum() and total < static
        ),
        routed_dense_flops=total,
        triple_dense_flops=static,
        vs_triple=delta.tolist(),
        mean=delta.mean(),
        sd=delta.std(ddof=1),
        median=np.median(delta),
        win_rate=(delta > 0).mean(),
        span=[delta.min(), delta.max()],
    )
    for f, s in {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(stats, indent=2),
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
