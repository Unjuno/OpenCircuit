from pathlib import Path
import numpy as np, json, sys

methods = ["14M", "31M", "70M", "mix"] + [f"layer{i}" for i in range(5)] + ["gate"]


def load(split, n):
    env = json.loads(Path(split + "_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt(split + ".csv", delimiter=",", skiprows=1)
    assert a.shape == (n, 62) and np.isfinite(a).all()
    z = a[:, :60].reshape(n, 10, 6)
    p = z[:, :, :3]
    assert np.isin(p, [0, 1]).all() and (np.diff(p, axis=2) <= 0).all()
    assert (z[:, :, 3:] >= 0).all() and np.isin(a[:, -2], range(4)).all()
    return p, z[:, :, 3:], a[:, -2:]


def intervals(y, indices, seed):
    draws = np.random.default_rng(seed).integers(16, size=(20000, 16))
    ci = {}
    q = 0.025 / len(indices)
    for i in indices:
        d = (y[:, -1] - y[:, i]).reshape(16, 12).mean(1)
        ci[methods[i]] = [d.mean(), *np.quantile(d[draws].mean(1), [q, 1 - q])]
    return ci


def report():
    load("pilot", 16)
    p, nll, extra = load("test", 192)
    h = p[:, :, 2]
    miss = ~h[:, :4].any(1)
    rows = ["method,prefix1,prefix2,em,novel,rescue,harm,nll,ppl"]
    for i, name in enumerate(methods):
        d = h[:, i] - h[:, 2]
        loss = nll[:, i].mean()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        *p[:, i].sum(0).astype(int),
                        int(h[miss, i].sum()),
                        (d > 0).sum(),
                        (d < 0).sum(),
                        loss,
                        np.exp(loss),
                    ],
                )
            )
        )
    ci = intervals(h, [0, 1, 2, 3, 6], 15001)
    out = dict(
        mean_lo_hi=ci,
        passes=bool(h[miss, -1].any() and all(z[1] > 1e-12 for z in ci.values())),
        switches=int(extra[:, 0].sum()),
        repeated_triples=int(extra[:, 1].sum()),
        whole_path_union=int(h[:, :9].any(1).sum()),
        oracle_new=int(h[miss, 4:9].any(1).sum()),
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
