from design import *
import sys


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][1:]
    )
    stats = {}
    rows = ["model,heads,margin,delta1,delta2,delta3,nll,accuracy"]
    for i, name in enumerate(["31", "70"]):
        x = np.loadtxt(f"metrics{i}.csv", delimiter=",").reshape(128, 11, 3, 2)
        assert np.isfinite(x).all() and x[:, :, :, 1].min() >= 0
        margins = x[:, :, :, 0]
        gain = margins - margins[:, :1]
        g = gain.mean(2)

        def top(v):
            return [
                ids(i)[1 + j][0]
                for j in np.argsort(-v[:, 1:9].mean(0), kind="stable")[:2]
            ]

        info = dict(
            heads=top(g),
            early=top(g[:64]),
            late=top(g[64:]),
            attention_match=set(top(g)) == set(ids(i)[9]),
        )
        for j, heads in enumerate(ids(i)):
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            name,
                            " ".join(map(str, heads)),
                            margins[:, j].mean(),
                            *gain[:, j].mean(0),
                            x[:, j, :, 1].mean(),
                            (margins[:, j] > 0).mean(),
                        ],
                    )
                )
            )
            if j >= 9:
                a, b = [g[:, k % 8 + 1] for k in heads]
                corr = np.corrcoef(a, b)[0, 1]
                info["selected" if j == 9 else "draw"] = dict(
                    correlation=corr,
                    interaction=(g[:, j] - a - b).mean(),
                    redundant=bool(
                        corr > 0.8 and g[:, j].mean() <= max(a.mean(), b.mean())
                    ),
                )
        stats[name] = info
    for f, s in {
        "summary.json": json.dumps(stats, indent=2),
        "results.csv": "\n".join(rows) + "\n",
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(stats)


if __name__ == "__main__":
    main()
