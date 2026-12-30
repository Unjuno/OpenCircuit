from pathlib import Path
import numpy as np, json, sys


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][1:]
    )
    y = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)[:, 26:]

    def hit(path):
        p = np.loadtxt(path, delimiter=",", dtype=int).reshape(128, 4, 3)
        return (p == y[:, None]).all(2)

    old = hit("../283/generated.csv")
    base = old[:, old.sum(0).argmax()]
    h = hit("generated.csv")
    rows = ["arm,hits,gain,loss,new,slot0,slot1,slot2,slot3,low,high"]
    ok = []
    draws = np.random.default_rng(285).integers(128, size=(20000, 128))
    for name, a in zip(json.loads(Path("config.yaml").read_text())["arms"], h.T):
        new = (a & ~old[:, 1:3].any(1)).sum()
        d = a.astype(int) - base
        ci = np.quantile(d[draws].mean(1), [0.025, 0.975])
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a.sum(),
                        (a & ~base).sum(),
                        (~a & base).sum(),
                        new,
                        *a.reshape(-1, 4).sum(0),
                        *ci,
                    ],
                )
            )
        )
        if new >= 2 and d.sum() >= 3:
            ok.append((name, int(a.sum())))
    stats = dict(passed=bool(ok), choice=max(ok, key=lambda x: x[1])[0] if ok else None)
    for f, s in {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(stats, indent=2),
    }.items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
