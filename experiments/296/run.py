from pathlib import Path
import numpy as np, json, sys


def decide(q):
    return q[:, 0] > q[:, 1]


def predict(k, y, train, test, penalty):
    center = y[train].mean(0)
    w = np.linalg.solve(
        k[np.ix_(train, train)] + penalty * np.eye(len(train)), y[train] - center
    )
    return np.clip(center + k[np.ix_(test, train)] @ w, 0, 1)


def main():
    import time, resource, runpy

    start = time.monotonic()
    sys.path.insert(0, "../293")
    from experiment import models, t

    t.set_num_threads(3)
    nets, fp, expected = models()
    x = t.tensor(np.loadtxt("../293/tables.csv", delimiter=",", dtype=int)[:, :12])
    features = []
    with t.no_grad():
        for m in nets[:1]:
            h = t.cat(
                [
                    m.gpt_neox(b, use_cache=False).last_hidden_state[:, -1].double()
                    for b in x.split(40)
                ]
            )
            features.append(t.nn.functional.normalize(h))
        f = t.cat(features, 1)
        k = (f @ f.T).numpy()
    assert list(map(fp, nets)) == expected
    np.savetxt("kernel.csv", k, delimiter=",", fmt="%.11f")
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
