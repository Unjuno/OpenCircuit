import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "../212")
from dates import tables
from fit import score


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


def balanced(y):
    z = y.reshape(-1, 4)
    return (z[:, 0] + z[:, 1:].mean(1)) / 2


def report(save):
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"] == json.loads(Path("../215/smol.json").read_text())["frozen"]
    )
    cfg = json.loads(Path("config.yaml").read_text())
    assert cfg == json.loads(Path("../217/config.yaml").read_text())
    gold = np.array([y for g in tables(cfg)["pair_test"] for q, y in g])
    x = np.loadtxt("../217/pair_test.csv", delimiter=",")
    sm = np.loadtxt("smol.csv", delimiter=",", dtype=int)
    assert sm.shape == (1920, 12)
    target, answer = decoded("SmolLM2-135M", [sm[:, :6], sm[:, 6:]], save)
    np.testing.assert_array_equal(target, gold)
    y, p, q, r, s = decoded(
        "14",
        [x[:, :3].astype(int)] + [x[:, [3, 4, i]].astype(int) for i in [5, 6, 25, 26]],
        save,
    )
    np.testing.assert_array_equal(y, gold)
    models = json.loads(Path("../211/lock.json").read_text())["models"]
    gate = score(x[:, 7:25], models, "A") >= models["A"]["threshold"]
    base = answer == gold
    hits = dict(
        smol=base,
        intact=p == gold,
        mask=q == gold,
        invert=r == gold,
        pair=s == gold,
        A_pair=np.where(gate, s, p) == gold,
    )
    hits["oracle_A"] = base | hits["A_pair"]
    hits["oracle_all"] = np.any(list(hits.values()), axis=0)
    d = np.column_stack([balanced(h) - balanced(base) for h in hits.values()])
    rng = np.random.default_rng(21801)
    sims = np.vstack([d[rng.integers(480, size=(250, 480))].mean(1) for _ in range(80)])
    ci = np.quantile(sims, [0.025, 0.975], axis=0)
    rows = [
        "method,lookup,cross,balanced,rescue,harm,rescue_rate,harm_rate,delta,low,high"
    ]
    for i, (k, h) in enumerate(hits.items()):
        win = int((h & ~base).sum())
        loss = int((~h & base).sum())
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        h[::4].sum(),
                        h.sum() - h[::4].sum(),
                        balanced(h).mean(),
                        win,
                        loss,
                        win / (~base).sum(),
                        loss / base.sum(),
                        d[:, i].mean(),
                        *ci[:, i],
                    ],
                )
            )
        )
    out = dict(
        route=bool((hits["A_pair"] & ~base).sum() >= 48),
        errors=int((~base).sum()),
        unique=int(len(set(answer))),
        prefix_errors=int(
            (np.array([a[:4] for a in answer]) != np.array([a[:4] for a in gold])).sum()
        ),
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    save = "--save" in sys.argv
    for name, s in zip(["results.csv", "summary.json"], report(save)):
        if save:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
