from pathlib import Path
import json, time, runpy
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def events(h):
    a = h[:, [0]]
    b = h[:, [1, 2, 4]]
    return np.stack([~a & b, a & ~b], axis=-1)


def decide(scores, cut):
    benefit = scores[:, :, 0] - scores[:, :, 1]
    return np.where(benefit.max(1) > cut, np.array([1, 2, 4])[benefit.argmax(1)], 0)


def main():
    start = time.monotonic()
    prev = runpy.run_path("../38/evaluate.py")
    gate = prev["gate"]
    x = np.load("features.npz")["x"][:, :10]
    assert x.shape == (2688, 10)
    h = np.loadtxt("audit.csv", delimiter=",", skiprows=1, max_rows=640, dtype=int)[
        :, :5
    ].astype(bool)
    assert np.array_equal(
        h,
        np.loadtxt(
            "../37/audit.csv", delimiter=",", skiprows=1, max_rows=640, dtype=int
        ),
    )
    baseline, it = prev["train"](x, h, 10)
    old = gate.choose(baseline.mean(0)[128:], 4, 0.1)
    z = StandardScaler().fit(x[:512]).transform(x)
    labels = events(h[:512]).reshape(512, 6)
    fits = []
    steps = 0
    for k in range(10):
        tables = np.random.default_rng(k).integers(256, size=256)
        idx = (2 * tables[:, None] + np.arange(2)).flatten()
        responses = []
        for y in labels.T:
            m = LogisticRegression(C=0.1, max_iter=300).fit(z[idx], y[idx])
            responses.append(m.predict_proba(z[512:])[:, 1])
            steps += int(m.n_iter_[0])
        fits.append(np.stack(responses, 1).reshape(-1, 3, 2))
    scores = np.mean(fits, 0)

    def rank(c):
        a = decide(scores[:128], c)
        return gate.paired(h[512:], a).sum(), (a == 0).sum(), c

    cut = max(json.loads(Path("config.yaml").read_text())["thresholds"], key=rank)
    new = decide(scores[128:], cut)
    np.savetxt(
        "choices.csv",
        np.column_stack([old, new, scores[128:, 2]]),
        fmt=["%d", "%d", "%.17g", "%.17g"],
        delimiter=",",
        header="old,new,rescue,harm",
        comments="",
    )
    Path("fit.json").write_text(
        json.dumps(
            dict(
                cut=cut,
                old_iterations=it,
                new_iterations=steps,
                seconds=time.monotonic() - start,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
