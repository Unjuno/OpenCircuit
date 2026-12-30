import sys
from sklearn.metrics import roc_auc_score, average_precision_score
from fit import fit, load, policies, Path, json, np


def report():
    lock = json.loads(Path("lock.json").read_text())
    replay = fit()
    for k, v in replay.items():
        if k in ("coef", "bias"):
            np.testing.assert_allclose(v, lock[k], rtol=0, atol=1e-10)
        else:
            assert lock[k] == v
    x = load("test")
    loss, hit, take = policies(x, lock)
    methods = ["base", "instruct", "mean", "always", "reverse", "gate"]
    draws = np.random.default_rng(17901).integers(24, size=(20000, 24))
    out = dict(
        selected=lock["selected"],
        disagreements=int(x[:, 10].sum()),
        taken=int(take.sum()),
        novel=int(hit[~hit[:, :5].any(1), 5].sum()),
    )
    # Exploratory token diagnostics on disagreements only.
    a = x[x[:, 10] == 1]
    score = a[:, 11:] @ lock["coef"] + lock["bias"]
    for label, sign in [("rescue", 1), ("harm", -1)]:
        event = sign * (a[:, 7] - a[:, 1]) > 0
        out[label] = dict(
            count=int(event.sum()), taken=int((event & (score > 0)).sum())
        )
        if 0 < event.sum() < len(event):
            out[label].update(
                auc=roc_auc_score(event, sign * score),
                ap=average_precision_score(event, sign * score),
            )
    rows = ["method,em,nll,ppl,gate_rescue,gate_harm"]
    for i, m in enumerate(methods):
        d = hit[:, 5] - hit[:, i]
        n = loss[:, i].mean()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        m,
                        int(hit[:, i].sum()),
                        n,
                        np.exp(n),
                        (d > 0).sum(),
                        (d < 0).sum(),
                    ],
                )
            )
        )
    for label, y in [("em", hit), ("nll_gain", -loss)]:
        ci = {}
        for i, m in enumerate(methods[:-1]):
            d = (y[:, 5] - y[:, i]).reshape(24, 12).mean(1)
            ci[m] = [d.mean(), *np.quantile(d[draws].mean(1), [0.005, 0.995])]
        out[label] = ci
    out["passes"] = bool(
        out["selected"] == "gate"
        and out["novel"]
        and all(v[1] > 0 for v in out["em"].values())
    )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
