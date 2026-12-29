import csv, io, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def excess(gain, selected, idx):
    g = gain.reshape(-1, 2).sum(1)
    s = selected.reshape(-1, 2).mean(1)
    actual = (gain * selected).reshape(-1, 2).sum(1)
    return actual[idx].sum(1) - s[idx].mean(1) * g[idx].sum(1)


def main():
    cfg = json.loads(Path("config.yaml").read_text())
    p = np.loadtxt("scores.csv", skiprows=1, delimiter=",").reshape(3, 2048, 2)
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        "book selected rescue damage missed_rescue uniform_net excess lower upper rescue_prevalence rescue_auc rescue_ap harm_prevalence harm_auc harm_ap brier".split()
    )
    rng = np.random.default_rng(cfg["seed"])
    passed = True
    for k, (base_p, alt_p) in zip(cfg["books"], p.transpose(0, 2, 1)):
        y = np.loadtxt(f"../{k}/audit.csv", skiprows=641, delimiter=",", dtype=int)
        selected = (
            np.genfromtxt(f"../{k}/choices.csv", delimiter=",", names=True, dtype=int)[
                "full"
            ]
            == 4
        )
        gap = alt_p - base_p
        assert (gap[selected] > 0.1).all()
        gain = y[:, 4] - y[:, 0]
        rescue, damage = gain == 1, gain == -1
        stats = []
        for mask, label, score in [
            (y[:, 0] == 0, rescue, gap),
            (y[:, 0] == 1, damage, -gap),
        ]:
            stats.extend(
                [
                    label[mask].mean(),
                    roc_auc_score(label[mask], score[mask]),
                    average_precision_score(label[mask], score[mask]),
                ]
            )
        draws = rng.integers(1024, size=(cfg["resamples"], 1024), dtype=np.int16)
        lo, hi = np.quantile(excess(gain, selected, draws), [0.025 / 3, 1 - 0.025 / 3])
        if lo <= 0:
            passed = False
        expected = gain.sum() * selected.mean()
        w.writerow(
            [
                k,
                selected.sum(),
                (selected & rescue).sum(),
                (selected & damage).sum(),
                (~selected & rescue).sum(),
                expected,
                gain[selected].sum() - expected,
                lo,
                hi,
                *stats,
                ((alt_p - y[:, 4]) ** 2).mean(),
            ]
        )
    out = dict(passed=passed)
    if "--save" in sys.argv:
        Path("results.csv").write_text(f.getvalue())
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == f.getvalue()
    assert json.loads(Path("summary.json").read_text()) == out
    print(out)


if __name__ == "__main__":
    main()
