from addition import Path, np, json
import sys


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../230/train_environment.json").read_text())["frozen"]
    )
    x = np.loadtxt("../230/train.csv", delimiter=",", dtype=int)
    sweep = np.loadtxt("sweep.csv", delimiter=",")
    assert sweep.shape == (96, 22)
    np.testing.assert_array_equal(x[:, 3], sweep[:, 0])
    ok = x[:, 0] == x[:, 3]
    z = sweep[:, 1:].reshape(96, 7, 3)
    np.testing.assert_array_equal(z[:, 3, 1:], x[:, 4:6])
    tens = (x[:, 1, None] == z[:, :, 1]) & ok[:, None]
    hits = tens & (x[:, 2, None] == z[:, :, 2])
    loss = z[:, :, 0] * ok[:, None]
    derivative = (loss[:, 4] - loss[:, 2]) / 0.02
    ref = np.loadtxt("../230/gradient.csv", delimiter=",")[0, 188]
    rows = ["group,scale,tens_nll,tens_correct,em_hits"]
    for k, sl in [
        ("all", slice(None)),
        ("plain", slice(48)),
        ("carry", slice(48, None)),
    ]:
        for i, m in enumerate([0, 0.5, 0.99, 1, 1.01, 1.5, 2]):
            rows.append(
                f"{k},{m},{loss[sl, i].mean()},{tens[sl, i].sum()},{hits[sl, i].sum()}"
            )
    valid = bool(abs(ref - derivative.mean()) <= 0.002)
    mu = loss.mean(0)
    out = dict(
        valid=valid,
        reference=ref,
        finite=derivative.mean(),
        plain=derivative[:48].mean(),
        carry=derivative[48:].mean(),
        overshoot=bool(ref > 0 and mu[2] < mu[3] < mu[0]) if valid else None,
        cancellation=bool(derivative[:48].mean() * derivative[48:].mean() < 0)
        if valid
        else None,
    )
    return "\n".join(rows) + "\n", json.dumps(out, indent=2) + "\n"


if __name__ == "__main__":
    for name, s in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(s)
        else:
            assert Path(name).read_text() == s
