from pathlib import Path
from math import comb
import json, numpy as np, sys


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(240, 9, 3)
    y = np.loadtxt("tables.csv", delimiter=",", dtype=int)[:, 26:]
    h = (p == y[:, None]).all(2)
    rows = ["model,scale,hits,first,repeat,slot0,slot1,slot2,slot3"]
    for i, a in enumerate(h.T):
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        [14, 31, 70][i // 3],
                        [1, 1.5, 4][i % 3],
                        a.sum(),
                        (p[:, i, 0] == y[:, 0]).sum(),
                        (p[:, i] == p[:, i, :1]).all(1).sum(),
                        *a.reshape(-1, 4).sum(0),
                    ],
                )
            )
        )
    stats = {}
    draws = np.random.default_rng(291).integers(240, size=(30000, 240))
    for name, (a, b) in zip(
        ["14_low_vs_intact", "14_low_vs_high", "31_high_vs_low", "70_high_vs_low"],
        [(1, 0), (1, 2), (5, 4), (8, 7)],
    ):
        delta = h[:, a].astype(int) - h[:, b]
        wins = int((delta > 0).sum())
        n = int((delta != 0).sum())
        seeds = delta.reshape(10, 24).mean(1)
        prob = sum(comb(n, k) for k in range(wins, n + 1)) / 2**n
        stats[name] = dict(
            wins=wins,
            losses=n - wins,
            p=prob,
            ci95=np.quantile(delta[draws].mean(1), [0.025, 0.975]).tolist(),
            by_seed=seeds.tolist(),
            mean=seeds.mean(),
            median=np.median(seeds),
            sd=seeds.std(ddof=1),
            win_rate=(seeds > 0).mean(),
            range=[seeds.min(), seeds.max()],
        )
    stats["passed"] = all(v["p"] <= 0.05 / 4 for v in stats.values())
    for f, s in {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(stats, indent=2),
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats["passed"], sep="\n")


if __name__ == "__main__":
    main()
