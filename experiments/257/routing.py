import re, sys, time, resource
from lists import np, Path, json, quads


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
                    bool(re.fullmatch(r"\[[0-9], [0-9], [0-9], [0-9]\]", s)),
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


