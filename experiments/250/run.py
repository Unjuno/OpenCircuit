from lists import Path, json, np, examples, triples
import sys, time, resource


def report():
    rows = ["task,model,hits,demo_copy,input_copy,extra_suffix,unique,max_count"]
    flags = []
    for op in ["sort", "reverse"]:
        pairs = list(examples(op))
        gold = np.array([y for q, y in pairs])
        demo = pairs[0][0].splitlines()[1]
        assert demo not in gold
        for path, n, models in [
            ("../245", 9, ["SmolLM2-135M", "SmolLM2-135M-Instruct"]),
            ("../246", 7, ["14", "70"]),
        ]:
            x = np.loadtxt(
                Path(path) / (op + ".csv"), delimiter=",", dtype=int
            ).reshape(48, 4, n)
            for i, m in enumerate(models + [models[0]]):
                d = {
                    tuple(r): s
                    for r, s in json.loads(Path("../246/" + m + ".json").read_text())
                }
                pred = np.array([d[tuple(r)] for r in x[:, i + 1]])
                counts = np.unique(pred, return_counts=True)[1]
                label = m if i < 2 else m + "_mixture"
                if (pred == demo).mean() >= 0.5:
                    flags.append([op, label])
                extra = sum(p.startswith(y) and p != y for p, y in zip(pred, gold))
                rows.append(
                    ",".join(
                        map(
                            str,
                            [
                                op,
                                label,
                                (pred == gold).sum(),
                                (pred == demo).sum(),
                                (pred == list(map(str, triples()))).sum(),
                                extra,
                                len(counts),
                                counts.max(),
                            ],
                        )
                    )
                )
    return "\n".join(rows) + "\n", json.dumps(dict(repetition=flags), indent=2) + "\n"


if __name__ == "__main__":
    start = time.monotonic()
    for name, s in zip(["results.csv", "summary.json"], report()):
        Path(name).write_text(s)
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
