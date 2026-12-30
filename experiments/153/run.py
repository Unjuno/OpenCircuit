from pathlib import Path
import json, time, numpy as np


def oracle(loss):
    return loss.mean(2).min(1), loss.min(1).mean(1)


def report():
    loss = np.loadtxt("../150/test.csv", delimiter=",", skiprows=1)[:, :60].reshape(
        192, 10, 6
    )[:, :, 3:]
    assert np.isfinite(loss).all() and (loss >= 0).all()
    base = oracle(loss[:, :4])
    expanded = oracle(loss[:, :9])
    draws = np.random.default_rng(
        json.loads(Path("config.yaml").read_text())["seed"]
    ).integers(16, size=(20000, 16))
    out = {}
    for name, a, b in zip(["sequence", "token"], base, expanded):
        assert (b <= a + 1e-12).all()
        d = (a - b).reshape(16, 12).mean(1)
        out[name] = dict(
            intact=a.mean(),
            expanded=b.mean(),
            gain=d.mean(),
            lo_hi=np.quantile(d[draws].mean(1), [0.0125, 0.9875]).tolist(),
            gate_minus_oracle=loss[:, 9].mean() - b.mean(),
        )
    out["passes"] = all(z["lo_hi"][0] > 1e-12 for z in out.values())
    rows = ["layer,helped,harmed,mean_help,mean_harm,net_gain"]
    for j in range(5):
        d = loss[:, 2] - loss[:, j + 4]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        j,
                        (d > 0).sum(),
                        (d < 0).sum(),
                        d[d > 0].mean(),
                        -d[d < 0].mean(),
                        d.mean(),
                    ],
                )
            )
        )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    t = time.perf_counter()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - t,
                numpy=np.__version__,
                model_calls=0,
                updates=0,
            )
        )
    )
