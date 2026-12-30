from lists import Path, json, np, triples
import sys, resource, time

sys.path.insert(1, "../248")
import runpy

select = runpy.run_path("../248/evaluate.py")["select"]


def generate():
    x = np.vstack(
        [
            np.loadtxt("../248/" + k + ".csv", delimiter=",", dtype=int)
            for k in ["sort", "reverse"]
        ]
    ).reshape(142, 4, 9)

    def read(name, ids):
        d = {
            tuple(r): s
            for r, s in json.loads(Path("../248/" + name + ".json").read_text())
        }
        return [d[tuple(r)] for r in ids]

    a = read("SmolLM2-135M", x[:, 1])
    b = read("SmolLM2-135M-Instruct", x[:, 2])
    c = read("SmolLM2-135M", x[:, 3])
    rows = []
    for r, strings in zip(triples() * 2, zip(a, b, c)):
        j, _ = select(list(strings), r)
        rows.append([*strings, strings[j]])
    return rows


if __name__ == "__main__":
    start = time.monotonic()
    generate()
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
