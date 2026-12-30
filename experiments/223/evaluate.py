import sys
from fit import json, Path, np, read, train, predict, score, utility
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def balanced(y):
    z = y.reshape(*y.shape[:-1], -1, 4)
    return (z[..., 0] + z[..., 1:].mean(-1)) / 2


def targeting(g, d):
    def parts(x):
        return np.stack([x[..., 0].mean(-1), x[..., 1:].mean((-2, -1))], axis=-1)

    return parts(g * d) - parts(g) * parts(d)


def metrics(y, p):
    return dict(
        count=int(y.sum()),
        auc=roc_auc_score(y, p) if np.unique(y).size == 2 else None,
        ap=average_precision_score(y, p) if y.any() else None,
        brier=brier_score_loss(y, p),
    )


def report():
    env = json.loads(Path("environment.json").read_text())
    donor = json.loads(Path("donor.json").read_text())
    assert env["updated"] == donor["updated"] == 0
    assert env["frozen"] == json.loads(Path("../215/smol.json").read_text())["frozen"]
    assert donor["sha"] == json.loads(Path("../220/gates.json").read_text())["sha"]
    x, a, b, task = read()
    models = json.loads(Path("lock.json").read_text())["models"]
    for k, m in train(x[:704], a[:704], b[:704]).items():
        np.testing.assert_array_equal(
            score(x, m) >= m["threshold"], score(x, models[k]) >= models[k]["threshold"]
        )
    gates = dict(
        never=np.zeros_like(a),
        always=np.ones_like(a),
        parser=task,
        structural=x[:, -1] >= 0,
    )
    gates.update({k: score(x, m) >= m["threshold"] for k, m in models.items()})
    d = b.astype(int) - a
    rows = [
        "split,method,lookup,cross,balanced,taken,rescue,harm,lookup_target,cross_target"
    ]
    v = slice(704, None)
    hits = {}
    for split, sl in [("train", slice(512)), ("cal", slice(512, 704)), ("val", v)]:
        for k, g in gates.items():
            y = np.where(g, b, a)[sl]
            diff = y.astype(int) - a[sl]
            eff = targeting(g[sl].reshape(-1, 4), d[sl].reshape(-1, 4))
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            split,
                            k,
                            y[::4].sum(),
                            y.sum() - y[::4].sum(),
                            balanced(y).mean(),
                            g[sl].sum(),
                            (diff > 0).sum(),
                            (diff < 0).sum(),
                            *eff,
                        ],
                    )
                )
            )
            if split == "val":
                hits[k] = y
    y = hits["combined"]
    take = gates["combined"][v].reshape(-1, 4)
    delta = d[v].reshape(-1, 4)
    eff = targeting(take, delta)
    idx = np.random.default_rng(22302).integers(64, size=(20000, 64))
    sims = np.concatenate(
        [targeting(take[i], delta[i]).mean(1) for i in np.array_split(idx, 40)]
    )
    out = dict(
        advance=bool(utility(y) > max(utility(a[v]), utility(b[v])) and eff.mean() > 0),
        targeting=eff.mean(),
        targeting_ci=np.quantile(sims, [0.025, 0.975]).tolist(),
        contrasts={},
        events={},
    )
    for k, h in hits.items():
        z = balanced(y) - balanced(h)
        out["contrasts"][k] = [
            float(z.mean()),
            *np.quantile(z[idx].mean(1), [0.025, 0.975]).tolist(),
        ]
    for k, m in models.items():
        out["events"][k] = {
            event: metrics(d[v] == sign, predict(x[v], m[event]))
            for event, sign in [("rescue", 1), ("harm", -1)]
        }
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
