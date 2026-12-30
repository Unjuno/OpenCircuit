from lists import np, json, Path, triples, examples
import sys


def decoded(name, arrays, save):
    path = Path(name + ".json")
    sequences = sorted({tuple(row) for a in arrays for row in a.tolist()})
    if save:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file("/tmp/" + name + "/tokenizer.json")
        path.write_text(
            json.dumps(
                [
                    [r, tok.decode(list(r), skip_special_tokens=False)]
                    for r in sequences
                ],
                indent=1,
            )
        )
    d = {tuple(r): s for r, s in json.loads(path.read_text())}
    assert sorted(d) == sequences
    return [np.array([d[tuple(r)] for r in a]) for a in arrays]


def load(save):
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    ops = ["sort", "reverse"]
    x = np.vstack(
        [np.loadtxt(k + ".csv", delimiter=",", dtype=int) for k in ops]
    ).reshape(180, 7, 9)
    gold, *p = decoded("SmolLM2-135M-Instruct", x.transpose(1, 0, 2), save)
    assert list(gold) == [y for k in ops for _, y in examples(k)]
    return gold, np.array(p).T, np.array(list(map(str, triples() * 2)))


def exact(d):
    from collections import Counter

    dist = Counter({0: 1})
    for a in d:
        nxt = Counter()
        for b, count in dist.items():
            nxt[b + a] += count
            nxt[b - a] += count
        dist = nxt
    return sum(v for k, v in dist.items() if k >= sum(d)) / 2 ** len(d)


def main():
    save = "--save" in sys.argv
    gold, p, x = load(save)
    h = p == gold[:, None]
    changed = x != gold
    assert changed.sum() == 120
    control = [0, 1, 2, 3, 5]
    exclusive = h[:, 4] & ~h[:, control].any(1) & changed
    rows = ["arm,sort,reverse,hits,changed,wrong_copy,import_wins,import_losses"]
    names = "base instruct mean host import random".split()
    for i, name in enumerate(names):
        a = h[:, i]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        a[:90].sum(),
                        a[90:].sum(),
                        a.sum(),
                        a[changed].sum(),
                        ((p[:, i] == x) & changed).sum(),
                        (h[:, 4] & ~a).sum(),
                        (~h[:, 4] & a).sum(),
                    ],
                )
            )
        )

    def margin(b):
        return int(b[:, 4].sum() - b[:, control].sum(0).max())

    rng = np.random.default_rng(262)
    d = (h[:, 4, None].astype(int) - h[:, control]).reshape(2, 30, 3, 5).mean((0, 2))
    samples = d[rng.integers(30, size=(30000, 30))].mean(1)
    totals = (
        (h[:, 4, None].astype(int) - h[:, control]).reshape(2, 30, 3, 5).sum((0, 2))
    )
    probs = {names[j]: exact(v.tolist()) for j, v in zip(control, totals.T)}
    stats = dict(
        p_grouped=probs,
        passed=bool(
            max(probs.values()) <= 0.01
            and margin(h) > 0
            and margin(h[changed]) >= 2
            and exclusive.sum() >= 2
        ),
        exclusive_changed=int(exclusive.sum()),
        total_margin=margin(h),
        changed_margin=margin(h[changed]),
        ci99=dict(
            zip(
                [names[i] for i in control],
                np.quantile(samples, [0.005, 0.995], axis=0).T.tolist(),
            )
        ),
    )
    for f, s in {
        "summary.json": json.dumps(stats, indent=2),
        "results.csv": "\n".join(rows) + "\n",
    }.items():
        if save:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
    print(*rows, stats, sep="\n")


if __name__ == "__main__":
    main()
