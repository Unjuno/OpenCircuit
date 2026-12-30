from fit import fit, load, np, Path, json, sys, cfg
from router import route


def report():
    models = json.loads(Path("choice.json").read_text())
    assert models == [fit(3), fit(8)]
    x = load("../141/test.csv")
    h = (x[:, 0] > x[:, 1:].max(1)).astype(int)
    m = json.loads(Path("../136/choice.json").read_text())[0]
    gate = h[np.arange(len(x)), route(x, m, m["threshold"])]
    winners = []
    for model in models:
        w = model["w"]
        a = x[:, :, : len(w)] @ w
        winners.append((a[:, 0] > a[:, 1:].max(1)).astype(int))
    intact, expanded = winners
    diffs = dict(
        intact=expanded - intact,
        large=expanded - h[:, 1],
        mix=expanded - h[:, 2],
        gate=expanded - gate,
        gate_minus_intact=gate - intact,
    )
    draws = np.random.default_rng(cfg["seed"]).integers(16, size=(20000, 16))
    ci = {}
    for name, d in diffs.items():
        a = d.reshape(16, 48).mean(1)
        ci[name] = [a.mean(), *np.quantile(a[draws].mean(1), [0.005, 0.995])]
    missed = ~h[:, :3].any(1) & (intact == 0)
    rows = ["method,hits,novel,rescue_vs_large,harm_vs_large"]
    for name, y in zip(["intact", "expanded", "gate"], [intact, expanded, gate]):
        d = y - h[:, 1]
        rows.append(
            ",".join(
                map(str, [name, y.sum(), y[missed].sum(), (d > 0).sum(), (d < 0).sum()])
            )
        )
    out = dict(
        mean_lo_hi=ci,
        passes=bool(
            expanded[missed].any()
            and all(ci[k][1] > 1e-12 for k in ["intact", "large", "mix", "gate"])
        ),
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
