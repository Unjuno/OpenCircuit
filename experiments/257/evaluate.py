from routing import np, Path, json, features, decoded, read, quads
from lists import examples
import sys


def route(f, w):
    scores = f @ w
    return (f[:, :, 6] * 10 + f[:, :, 9] + np.arange(5) * 0.001).argmax(1), 4 - scores[
        :, ::-1
    ].round(10).argmax(1)


def main():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    x = read("").reshape(128, 6, 12)
    gold, *p = decoded(
        "SmolLM2-135M-Instruct", x.transpose(1, 0, 2), "--save" in sys.argv
    )
    assert list(gold) == [y for k in ("sort", "reverse") for _, y in examples(k)]
    f = features(np.array(p).T.tolist(), quads() * 2)
    rule, choice = route(f, np.loadtxt("weights.csv"))
    h = np.array(p).T == gold[:, None]
    idx = np.arange(128)
    h = np.column_stack([h, h[idx, rule], h[idx, choice], h.any(1)])
    names = "base instruct mean scaled_base scaled_instruct rule learned oracle".split()
    rows = ["arm,sort,reverse,total,rescue_vs_mean,harm_vs_mean,exclusive"]
    draws = np.random.default_rng(257).integers(64, size=(50000, 64))
    ci = {}
    for j, (name, a) in enumerate(zip(names, h.T)):
        exclusive = a & ~h[:, :3].any(1)
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a[:64].sum(),
                        a[64:].sum(),
                        a.sum(),
                        (a & ~h[:, 2]).sum(),
                        (~a & h[:, 2]).sum(),
                        exclusive.sum(),
                    ],
                )
            )
        )
        if j < 6:
            d = (h[:, 6].astype(int) - a).reshape(2, 64).mean(0)
            ci[name] = np.quantile(
                d[draws].mean(1), [0.025 / 6, 1 - 0.025 / 6]
            ).tolist()
    passed = (
        all(v[0] > 0 for v in ci.values()) and (h[:, 6] & ~h[:, :3].any(1)).sum() >= 2
    )
    stats = dict(
        passed=bool(passed),
        learned_minus_control_family95=ci,
        selected=np.bincount(choice, minlength=5).tolist(),
    )
    files = {
        "summary.json": json.dumps(stats, indent=2),
        "results.csv": "\n".join(rows) + "\n",
        "choices.csv": "".join(f"{a},{b}\n" for a, b in zip(rule, choice)),
    }
    for k, s in files.items():
        if "--save" in sys.argv:
            Path(k).write_text(s)
        assert Path(k).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
