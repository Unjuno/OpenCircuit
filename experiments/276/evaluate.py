import sys, json
import numpy as np
from pathlib import Path


def score(p, y):
    h = (p == y[:, None]).all(2)
    counts = h.sum(0)
    names = "31 70 mean scaled31 scaled70 scaled_mean halved random".split()
    rows = [
        "arm,exact,first,rescue_vs_mean,harm_vs_mean,exclusive,slot0,slot1,slot2,slot3,slot_entropy_bits,repeated_triple"
    ]
    for i, name in enumerate(names):
        a = h[:, i]
        slots = a.reshape(-1, 4).sum(0)
        freq = slots[slots > 0] / max(a.sum(), 1)
        repeat = (p[:, i] == p[:, i, :1]).all(1)
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a.sum(),
                        (p[:, i, 0] == y[:, 0]).sum(),
                        (a & ~h[:, 2]).sum(),
                        (~a & h[:, 2]).sum(),
                        (a & ~h[:, :3].any(1)).sum(),
                        *slots,
                        round(float(-(freq * np.log2(freq)).sum()), 6),
                        repeat.sum(),
                    ],
                )
            )
        )
    passed = (
        counts[5] >= 3 + max(counts[:3].max(), counts[7])
        and counts[5] >= 2 + counts[3:5].max()
        and (h[:, 5] & ~h[:, :3].any(1)).sum() >= 2
    )
    draws = np.random.default_rng(269).integers(len(y), size=(20000, len(y)))
    ci = {}
    for i, name in enumerate(names):
        d = h[:, 5].astype(int) - h[:, i]
        ci[name] = np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist()
    return rows, dict(passed=bool(passed), scaled_mean_minus_arm_ci95=ci)


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][1:]
        and env["updated"] == 0
    )
    y = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)[:, 26:]
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(len(y), 8, 3)
    rows, stats = score(p, y)
    prior = np.loadtxt("../269/generated.csv", delimiter=",", dtype=int).reshape(
        len(y), 8, 3
    )
    np.testing.assert_array_equal(p[:, [0, 1, 2, 7]], prior[:, [0, 1, 2, 7]])
    matched = np.loadtxt("../274/generated.csv", delimiter=",", dtype=int).reshape(
        len(y), 23, 3
    )
    h = (p == y[:, None]).all(2)
    old = (matched == y[:, None]).all(2)
    winner = old.sum(0).argmax()
    stats["passed"] = bool(
        h[:, 5].sum() >= 2 + max(old.sum(0).max(), h[:, 3:5].sum(0).max())
        and (h[:, 5] & ~h[:, :3].any(1)).sum() >= 2
    )
    for j, name in [(1, "attention"), (winner, "best_draw")]:
        stats[name] = dict(
            both=int((h[:, 5] & old[:, j]).sum()),
            wins=int((h[:, 5] & ~old[:, j]).sum()),
            losses=int((~h[:, 5] & old[:, j]).sum()),
        )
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
