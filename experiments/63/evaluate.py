import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from run import magnitude, estimate


def main():
    a = np.loadtxt("../62/audit.csv", delimiter=",", skiprows=1)
    y = magnitude(a)
    x = abs(a[:, 24])
    p = np.loadtxt("choices.csv", skiprows=1)
    assert np.allclose(p, estimate(x[:512], y[:512], x[512:])[0])
    b = y[:512].mean()
    z = y[512:]
    d = (z - b) ** 2 - (z - p) ** 2
    rng = np.random.default_rng(json.loads(Path("config.yaml").read_text())["seed"])
    idx = rng.integers(16, size=(20000, 16))
    ci = np.quantile(d.reshape(16, 32).mean(1)[idx].mean(1), [0.025, 0.975]).tolist()
    rho = float(spearmanr(p, z).statistic)
    out = dict(rho=rho, interval=ci, passed=ci[0] > 0 and rho > 0)
    table = "method,mse,median_absolute_error\n"
    for name, pred in [("mean", b), ("linear", p)]:
        table += (
            f"{name},{np.mean((z - pred) ** 2):.12g},{np.median(abs(z - pred)):.12g}\n"
        )
    if "--save" in sys.argv:
        Path("results.csv").write_text(table)
        Path("summary.json").write_text(json.dumps(out, indent=2))
    assert Path("results.csv").read_text() == table
    assert json.loads(Path("summary.json").read_text()) == out
    print(out, table)


if __name__ == "__main__":
    main()
