from data import Path, json, sys, pairs
from vote import vote
import numpy as np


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


def report(save):
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    assert Path("config.yaml").read_bytes() == Path("../225/config.yaml").read_bytes()
    x = np.loadtxt("controls.csv", delimiter=",", dtype=int)
    sm = np.loadtxt("../225/timing.csv", delimiter=",", dtype=int)
    gate = np.loadtxt("../225/donor.csv", delimiter=",")[:, 1] >= 0
    assert x.shape == (768, 12) and sm.shape == (768, 18)
    gold = np.array([y for q, y in pairs("timing_test")])
    target, a, avg = decoded("14", [x[:, :3], x[:, 3:6], x[:, 9:12]], save)
    ref, b = decoded("70", [x[:, :3], x[:, 6:9]], save)
    smref, base, last = decoded(
        "SmolLM2-135M", [sm[:, :6], sm[:, 6:12], sm[:, [6, 7, 8, 9, 14, 15]]], save
    )
    for v in [target, ref, smref]:
        np.testing.assert_array_equal(v, gold)
    majority = np.array([vote(*row) for row in zip(base, a, b)])
    controls = dict(smol=base, py14=a, py70=b, average=avg, vote=majority)
    missed = ~np.any([v == gold for v in controls.values()], axis=0)
    candidates = dict(last=last, structural=np.where(gate, last, base))
    rows = ["method,lookup,cross,balanced,exclusive,rescue_vs_smol,harm_vs_smol"]
    rates = {}
    for k, z in {**controls, **candidates}.items():
        h = z == gold
        v = h.reshape(-1, 4)
        rates[k] = 3 * v[:, 0].astype(int) + v[:, 1:].sum(1)
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        k,
                        v[:, 0].sum(),
                        v[:, 1:].sum(),
                        rates[k].mean() / 6,
                        (h & missed).sum(),
                        (h & (base != gold)).sum(),
                        (~h & (base == gold)).sum(),
                    ],
                )
            )
        )
    names = [(k, j) for k in candidates for j in controls]
    delta = np.column_stack([rates[k] - rates[j] for k, j in names])
    rng = np.random.default_rng(22601)
    sims = np.vstack(
        [delta[rng.integers(192, size=(250, 192))].mean(1) / 6 for _ in range(80)]
    )
    ci = np.quantile(sims, [0.0025, 0.9975], axis=0)
    out = dict(
        missed=int(missed.sum()),
        passed={
            k: bool((ci[0, i * 5 : i * 5 + 5] > 0).all())
            for i, k in enumerate(candidates)
        },
        contrasts=dict(
            zip(
                ["-".join(z) for z in names],
                np.column_stack([delta.mean(0) / 6, ci.T]).tolist(),
            )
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
