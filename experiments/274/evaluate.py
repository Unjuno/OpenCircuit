from design import actions, np, json, Path
import sys


def main():
    z = actions()
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][1:]
    )
    y = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)[:, 26:]
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(len(y), len(z), 3)
    prior = np.loadtxt("../269/generated.csv", delimiter=",", dtype=int).reshape(
        len(y), 8, 3
    )
    np.testing.assert_equal(p[:, :2], prior[:, [2, 5]])
    h = (p == y[:, None]).all(2)
    c = h.sum(0)
    a = h[:, 1]
    draws = np.random.default_rng(274).integers(len(a), size=(20000, len(a)))
    rows = [
        "arm,exact,selected_wins,selected_losses,ties,slot0,slot1,slot2,slot3,delta_low,delta_high,heads31,heads70"
    ]
    for j, v in enumerate(h.T):
        delta = a.astype(int) - v
        bounds = np.quantile(delta[draws].mean(1), [0.025, 0.975])
        name = ["mean", "selected", "uniform"][j] if j < 3 else str(27401 + j - 3)
        ids = [" ".join(map(str, np.flatnonzero(x > 1))) for x in z[j]]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        v.sum(),
                        (a & ~v).sum(),
                        (~a & v).sum(),
                        (a == v).sum(),
                        *v.reshape(-1, 4).sum(0),
                        *bounds,
                        *ids,
                    ],
                )
            )
        )
    r = c[3:]
    stats = dict(
        passed=bool(c[1] > c[2:].max()),
        selected=int(c[1]),
        uniform=int(c[2]),
        random_max=int(r.max()),
        random_min=int(r.min()),
        random_mean=r.mean(),
        random_median=np.median(r),
        random_sd=r.std(ddof=1),
        strict_win_rate=(r < c[1]).mean(),
        ties=int((r == c[1]).sum()),
        unique_draws=len(np.unique(z[3:], axis=0)),
    )
    for f, s in {
        "summary.json": json.dumps(stats, indent=2),
        "results.csv": "\n".join(rows) + "\n",
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(stats)


if __name__ == "__main__":
    main()
