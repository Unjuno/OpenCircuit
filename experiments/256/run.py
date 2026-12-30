import re, sys, time, resource
from lists import np, Path, json, triples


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


def features(strings, inputs):
    rows = []
    for row, x in zip(strings, inputs):
        for s in row:
            rows.append(
                [
                    sorted(filter(str.isdigit, s)) == sorted(map(str, x)),
                    bool(re.fullmatch(r"\[[0-9], [0-9], [0-9]\]", s)),
                    s == str(x),
                    row.count(s) / 5,
                ]
            )
    a = np.array(rows).reshape(-1, 5, 4)
    m = np.broadcast_to(np.eye(5), (len(a), 5, 5))
    return np.concatenate(
        [
            np.ones((*a.shape[:2], 1)),
            m,
            a,
            (m[:, :, :, None] * a[:, :, None, :]).reshape(len(a), 5, 20),
        ],
        axis=2,
    )


def fit(f, y):
    x = f.reshape(-1, 30)
    return np.linalg.solve(x.T @ x + np.eye(30), x.T @ y.flatten().astype(float))


def read(prefix):
    return np.vstack(
        [
            np.loadtxt(prefix + k + ".csv", delimiter=",", dtype=int)
            for k in ["sort", "reverse"]
        ]
    )


def run(save=False):
    start = time.monotonic()
    old = read("../245/").reshape(96, 4, 9)
    arms = list(old.transpose(1, 0, 2))
    for n in [255, 254]:
        a = read(f"../{n}/screen_")
        np.testing.assert_array_equal(old[:, 0], a[:, :9])
        arms.append(np.column_stack([a[:, 9], a[:, 34:42]]))
    gold, *p = decoded("SmolLM2-135M-Instruct", arms, save)
    h = np.array(p).T == gold[:, None]
    f = features(np.array(p).T.tolist(), triples() * 2)
    scores = np.empty(h.shape)
    for i in range(6):
        mask = np.arange(96) % 48 // 8 == i
        scores[mask] = f[mask] @ fit(f[~mask], h[~mask])
    idx = np.arange(96)
    rule = (f[:, :, 6] * 10 + f[:, :, 9] + idx[:5] * 0.001).argmax(1)
    choice = 4 - scores[:, ::-1].round(10).argmax(1)
    if save:
        Path("environment.json").write_text(
            json.dumps(
                dict(
                    seconds=time.monotonic() - start,
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    updated_donor=0,
                ),
                indent=2,
            )
        )
        np.savetxt(
            "choices.csv", np.column_stack([rule, choice]), fmt="%d", delimiter=","
        )
    np.testing.assert_array_equal(
        np.loadtxt("choices.csv", delimiter=","), np.column_stack([rule, choice])
    )
    return np.column_stack([h, h[idx, rule], h[idx, choice], h.any(1)])


if __name__ == "__main__":
    run("--save" in sys.argv)
