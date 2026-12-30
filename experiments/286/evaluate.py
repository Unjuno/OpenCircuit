import sys, json
import numpy as np
from pathlib import Path


def score(p, y):
    h = (p == y[:, None]).all(2)
    counts = h.sum(0)
    names = "31 70 mean scaled31 scaled70 scaled_mean attention margin average".split()
    rows = [
        "arm,exact,first,rescue_vs_mean,harm_vs_mean,exclusive,slot0,slot1,slot2,slot3,slot4,slot_entropy_bits,repeated_triple"
    ]
    for i, name in enumerate(names):
        a = h[:, i]
        slots = a.reshape(-1, 5).sum(0)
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
    from math import comb

    probs = {}
    for i, name in enumerate(names):
        if i == 5:
            continue
        wins = int((h[:, 5] & ~h[:, i]).sum())
        n = int((h[:, 5] != h[:, i]).sum())
        probs[name] = sum(comb(n, k) for k in range(wins, n + 1)) / 2**n
    exclusive = int((h[:, 5] & ~h[:, :3].any(1)).sum())
    repeats = (p == p[:, :, :1]).all(2).sum(0)
    passed = (
        max(probs.values()) <= 0.05 / 8
        and exclusive >= 2
        and repeats[5] <= repeats[2] + 4
    )
    seeds = h.reshape(10, 40, 9).mean(1)
    delta = seeds[:, 5] - seeds[:, 2]
    dispersion = dict(
        hits_by_seed=(seeds * 40).astype(int).tolist(),
        win_rate=float((delta > 0).mean()),
        mean=float(delta.mean()),
        median=float(np.median(delta)),
        sample_sd=float(delta.std(ddof=1)),
        range=[float(delta.min()), float(delta.max())],
    )
    draws = np.random.default_rng(270).integers(len(y), size=(20000, len(y)))
    ci = {}
    for i, name in enumerate(names):
        d = h[:, 5].astype(int) - h[:, i]
        ci[name] = np.quantile(d[draws].mean(1), [0.025, 0.975]).tolist()
    return rows, dict(
        passed=bool(passed),
        p=probs,
        seed_delta=dispersion,
        scaled_mean_minus_arm_ci95=ci,
    )


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][1:]
        and env["updated"] == 0
    )
    y = np.loadtxt("tables.csv", delimiter=",", dtype=int)[:, 32:]
    p = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(len(y), 9, 3)
    rows, stats = score(p, y)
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
