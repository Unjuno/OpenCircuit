from cycles import np, Path, json, cfg, examples, rule
import sys


def main():
    py = cfg.get("family") == "pythia"
    root = Path("../70" if py else "../27")
    e = json.loads(Path("environment.json").read_text())
    assert (
        e["updated"] == 0
        and e["frozen"] == json.loads((root / "environment.json").read_text())["frozen"]
    )
    cases = list(examples())
    x = np.loadtxt("generated.csv", dtype=int, delimiter=",").reshape(
        len(cases), -1, 3 if py else 7
    )
    path = Path("decoded.json")
    if "--save" in sys.argv:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(
            "/tmp/" + cfg["models"][0 if py else 3] + "/tokenizer.json"
        )
        path.write_text(
            json.dumps(
                [
                    [r, tok.decode(list(r), skip_special_tokens=False)]
                    for r in sorted(
                        set(map(tuple, x.reshape(-1, x.shape[-1]).tolist()))
                    )
                ],
                indent=1,
            )
        )
    table = {tuple(k): s for k, s in json.loads(path.read_text())}
    p = np.array([[table[tuple(r)] for r in row] for row in x])
    assert list(p[:, 0]) == [r[-1] for r in cases]
    h = p[:, 1:] == p[:, :1]
    carry = np.array([r[2] for r in cases])
    names = (
        "14 31 70 pair triple scaled14 scaled31 scaled70 scaled_pair scaled_triple"
        if py
        else "base selected opposite random instruct mean"
    ).split()
    intact = list(range(5)) if py else [0, 4, 5]
    new = h & ~h[:, intact].any(1)[:, None]
    rows = ["arm,exact,gain,harm,exclusive,copy,carry,step1,step2,step3,step5"]
    eligible = []
    for j, a in enumerate(h.T):
        b = h[:, j % 5] if py else h[:, 0]
        copy = sum(
            bool(v.strip()) and v.strip() in r[-2] for v, r in zip(p[:, j + 1], cases)
        )
        harm = (~a & b).sum()
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        names[j],
                        a.sum(),
                        (a & ~b).sum(),
                        harm,
                        new[:, j].sum(),
                        copy,
                        a[carry].sum(),
                        *a.reshape(-1, 4).sum(0),
                    ],
                )
            )
        )
        if a.sum() >= h[:, intact].sum(0).max() + 2 and harm <= 2:
            eligible.append(names[j])
    stats = dict(
        rule=sum(rule(q) == y for _, _, _, q, y in cases),
        carry_n=int(carry.sum()),
        oracle=int(h.any(1).sum()),
    )
    if py:
        stats.update(passed=bool(eligible), eligible=eligible)
    else:
        draws = np.random.default_rng(306).integers(16, size=(30000, 16))
        ci = {}
        for i, n in enumerate(names):
            if i == 1:
                continue
            d = (h[:, 1].astype(int) - h[:, i]).reshape(-1, 4).mean(1)
            ci[n] = np.quantile(d[draws].mean(1), [0.005, 0.995]).tolist()
        stats.update(
            passed=bool(min(v[0] for v in ci.values()) > 0 and new[:, 1].sum() >= 2),
            ci99=ci,
        )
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
