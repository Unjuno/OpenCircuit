from lock import load, json, Path, np
from router import route, features, labels
from sklearn.metrics import roc_auc_score, average_precision_score
import sys


def report():
    m, c = json.loads(Path("../136/choice.json").read_text())
    assert Path("router.py").read_bytes() == Path("../136/router.py").read_bytes()
    cfg = json.loads(Path("config.yaml").read_text())
    prior = json.loads(Path("../134/config.yaml").read_text())
    prev = json.loads(Path("../136/config.yaml").read_text())
    assert (
        len(
            set(
                prev["dev"]
                + prev["test"]
                + prior["dev"]
                + prior["test"]
                + cfg["dev"]
                + cfg["test"]
            )
        )
        == 52
    )
    x = load("test.csv")
    assert len(x) == 192
    j, k = [route(x, a, a["threshold"]) for a in [m, c]]
    h = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    y = np.column_stack(
        [h[:, [0, 1, 2, 5]], h[np.arange(192), k], h[np.arange(192), j]]
    )
    names = ["14M", "31M", "mix", "layer2", "intact_router", "response_router"]
    rows = ["method,hits,novel,rescue,harm"]
    missed = ~h[:, :3].any(1)
    for name, r in zip(names, y.T):
        d = r - h[:, 1]
        rows.append(
            ",".join(
                map(str, [name, r.sum(), r[missed].sum(), (d > 0).sum(), (d < 0).sum()])
            )
        )
    draws = np.random.default_rng(cfg["seed"]).integers(16, size=(20000, 16))
    ci = {}
    for i in range(4):
        d = (y[:, -1] - y[:, i]).reshape(16, 12).mean(1)
        ci[names[i]] = [d.mean(), *np.quantile(d[draws].mean(1), [0.00625, 0.99375])]
    metrics = {}
    f = features(x, m["paths"])
    p = (((f - m["mu"]) / m["sd"]) @ m["w"] + m["bias"]).clip(0, 1)
    for i, name in enumerate(["rescue", "harm"]):
        a = labels(x, m["paths"])[:, :, i].flatten()
        b = p[:, :, i].flatten()
        metrics[name] = dict(
            events=int(a.sum()),
            brier=((a - b) ** 2).mean(),
            auc=roc_auc_score(a, b),
            ap=average_precision_score(a, b),
        )
        changed = (x.argmax(1)[:, m["paths"]] != x.argmax(1)[:, 1, None]).flatten()
        metrics[name + "_changed"] = dict(
            n=int(changed.sum()),
            events=int(a[changed].sum()),
            auc=roc_auc_score(a[changed], b[changed]),
            ap=average_precision_score(a[changed], b[changed]),
            brier=((a[changed] - b[changed]) ** 2).mean(),
        )
    out = dict(
        mean_lo_hi=ci,
        interventions=int((j != 1).sum()),
        metrics=metrics,
        oracle_new=int(h[missed, 3:].any(1).sum()),
        passes=bool(y[missed, -1].any() and all(v[1] > 0 for v in ci.values())),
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
        print(s)
