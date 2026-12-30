from addition import examples, np, Path, json
import sys


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"] == json.loads(Path("../215/smol.json").read_text())["frozen"]
    )
    x = np.loadtxt("answers.csv", delimiter=",", dtype=int)
    assert x.shape == (320, 9)
    prefix = x[:, :2] == x[:, 3:5]
    ok = prefix.all(1)
    hit = ok[:, None] & (x[:, 2, None] == x[:, 5:])
    carry = np.array([c for q, y, c in examples()])
    rows = ["group,action,correct,em,rescue,harm,net,wrong1,wrong2,wrong3"]
    names = ["intact", "double", "zero", "random"]
    for label, ix in [("all", np.ones(320, bool)), ("plain", ~carry), ("carry", carry)]:
        a = hit[ix, 0]
        for j, name in enumerate(names):
            h = hit[ix, j]
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            label,
                            name,
                            h.sum(),
                            h.mean(),
                            (h & ~a).sum(),
                            (~h & a).sum(),
                            h.sum() - a.sum(),
                            (~prefix[ix, 0]).sum(),
                            (prefix[ix, 0] & ~prefix[ix, 1]).sum(),
                            (ok[ix] & ~h).sum(),
                        ],
                    )
                )
            )
    d = hit[:, 1, None].astype(int) - hit[:, [0, 2, 3]]
    rng = np.random.default_rng(22902)
    sims = np.vstack(
        [
            sum(
                d[group][rng.integers(160, size=(250, 160))].mean(1)
                for group in [~carry, carry]
            )
            / 2
            for _ in range(80)
        ]
    )
    ci = np.quantile(sims, [0.025 / 3, 1 - 0.025 / 3], axis=0)
    out = dict(
        passed=bool((ci[0] > 0).all()),
        contrasts=dict(
            zip(
                ["intact", "zero", "random"],
                np.column_stack([d.mean(0), ci.T]).tolist(),
            )
        ),
        reachable=int((ok & ~hit[:, 0]).sum()),
        changed=int((x[:, 5] != x[:, 6]).sum()),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
