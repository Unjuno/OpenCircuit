from cycles import np, json, Path, examples, cfg, rule
import sys


def main():
    save = "--save" in sys.argv
    smol = cfg.get("family") == "smol"
    root = "../27" if smol else "../70"
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path(root + "/environment.json").read_text())["frozen"]
    )
    names = (
        "base instruct mean scaled_base scaled_instruct scaled_mean half random"
        if smol
        else "14 31 70 pair triple scaled14 scaled31 scaled70 scaled_pair scaled_triple"
    ).split()
    singles = 2 if smol else 3
    controls = [0, 1, 2, 0, 1, 2, 2, 2] if smol else list(range(5)) * 2
    cases = list(examples())
    x = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(
        len(cases), 1 + len(names), 3
    )
    seq = sorted(set(map(tuple, x.reshape(-1, 3).tolist())))
    path = Path("decoded.json")
    if save:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(
            "/tmp/" + cfg["models"][3 if smol else 0] + "/tokenizer.json"
        )
        path.write_text(
            json.dumps(
                [[k, tok.decode(list(k), skip_special_tokens=False)] for k in seq],
                indent=1,
            )
        )
    table = {tuple(k): s for k, s in json.loads(path.read_text())}
    assert sorted(table) == seq
    s = np.array([[table[tuple(k)] for k in r] for r in x])
    assert list(s[:, 0]) == [r[-1] for r in cases]
    h = s[:, 1:] == s[:, :1]
    intact = h[:, :singles].any(1)
    upper = h.any(1)
    control = np.array([rule(q, sep) == y for _, _, _, sep, _, q, y in cases])
    hit = np.column_stack([h, intact, upper, control])
    days = np.array([r[0] == "days" for r in cases])
    wrap = np.array([r[4] for r in cases])
    groups = [d & w for d in [days, ~days] for w in [~wrap, wrap]]
    rows = [
        "arm,exact,days,days_wrap,months,months_wrap,macro_accuracy,rescue,harm,copy"
    ]
    eligible = []
    for j, name in enumerate(names + ["donor_oracle", "bank_oracle", "rule"]):
        a = hit[:, j]
        b = h[:, controls[j]] if j < len(names) else intact
        gain = (a & ~b).sum()
        harm = (b & ~a).sum()
        copy = (
            sum(
                bool(v.strip()) and v.strip() in r[-2]
                for r, v in zip(cases, s[:, j + 1])
            )
            if j < len(names)
            else ""
        )
        if j < len(names) and gain >= 2 and harm <= 2:
            eligible.append(name)
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a.sum(),
                        *[a[m].sum() for m in groups],
                        round(np.mean([a[m].mean() for m in groups]), 6),
                        gain,
                        harm,
                        copy,
                    ],
                )
            )
        )
    extra = int(intact.sum() - h[:, :singles].sum(0).max())
    stats = dict(
        passed=extra >= 4 and bool(eligible),
        extra=extra,
        eligible=eligible,
        strata=[int(m.sum()) for m in groups],
    )
    for f, v in {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(stats, indent=2),
    }.items():
        if save:
            Path(f).write_text(v)
        assert Path(f).read_text() == v
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
