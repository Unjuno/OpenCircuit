from addition import Path, np, json
from arms import names
import sys


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("actions.csv", delimiter=",", dtype=int)
    assert x.shape == (96, 48)
    np.testing.assert_array_equal(
        x[:, :6], np.loadtxt("../230/train.csv", delimiter=",")
    )
    pred = x[:, 3:].reshape(96, len(names), 3)
    hit = (pred == x[:, None, :3]).all(2)
    baseline = hit[:, :3].any(1)
    rows = ["action,correct,plain,carry,exclusive,rescue_vs_base,lost_vs_base"]
    for k, h in zip(names, hit.T):
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        h.sum(),
                        h[:48].sum(),
                        h[48:].sum(),
                        (h & ~baseline).sum(),
                        (h & ~hit[:, 0]).sum(),
                        (~h & hit[:, 0]).sum(),
                    ],
                )
            )
        )
    best = max(
        range(3, len(names), 2), key=lambda i: (hit[:, i].sum(), hit[48:, i].sum())
    )
    a = hit[:, best]
    diff = a[:, None].astype(int) - hit[:, [0, 1, 2, best + 1]]
    rng = np.random.default_rng(23302)
    sims = (
        sum(diff[j + rng.integers(48, size=(20000, 48))].mean(1) for j in (0, 48)) / 2
    )
    ci = np.quantile(sims, [0.025, 0.975], axis=0)
    out = dict(
        selected=names[best],
        advance=bool(
            (diff[:, :3].sum(0) >= 2).all()
            and diff[:, 3].sum() > 0
            and (a & ~baseline).any()
        ),
        baseline_oracle=int(baseline.sum()),
        all_real_oracle=int((baseline | hit[:, 3::2].any(1)).sum()),
        contrasts=dict(
            zip(
                names[:3] + ["permuted"], np.column_stack([diff.mean(0), ci.T]).tolist()
            )
        ),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
