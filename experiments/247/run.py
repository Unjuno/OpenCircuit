from lists import np, json, Path, triples
from collections import Counter
import time, resource


def select(strings, input_digits, inventory=True, support=True):
    expected = Counter(map(str, input_digits))
    valid = [Counter(c for c in s if c.isdigit()) == expected for s in strings]
    best = max(
        range(3),
        key=lambda j: (
            valid[j] and inventory,
            strings.count(strings[j]) if support else 0,
            j,
        ),
    )
    return best, valid


def run():
    x = np.vstack(
        [
            np.loadtxt("../245/" + k + ".csv", delimiter=",", dtype=int)
            for k in ["sort", "reverse"]
        ]
    ).reshape(96, 4, 9)
    maps = [
        {
            tuple(k): v
            for k, v in json.loads(
                Path("../246/SmolLM2-135M" + suffix + ".json").read_text()
            )
        }
        for suffix in ["", "-Instruct", ""]
    ]
    out = []
    for row, digits in zip(x[:, 1:], triples() * 2):
        strings = [m[tuple(ids)] for m, ids in zip(maps, row)]
        j, v = select(strings, digits)
        out.append(
            [
                j,
                select(strings, digits, False)[0],
                select(strings, digits, True, False)[0],
                *v,
            ]
        )
    return np.array(out, dtype=int)


if __name__ == "__main__":
    start = time.monotonic()
    np.savetxt("choices.csv", run(), delimiter=",", fmt="%d")
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                neural_forwards=0,
                updates=0,
            ),
            indent=2,
        )
    )
