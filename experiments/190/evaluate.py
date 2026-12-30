import json, sys
from pathlib import Path
import numpy as np


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    env = json.loads(Path("train_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    raw = np.loadtxt("train.csv", delimiter=",", skiprows=1)
    z = raw.reshape(120, 13, 9)
    assert np.isfinite(z).all() and np.isin(z[:, :, 3:6], [0, 1]).all()
    np.testing.assert_allclose(
        z[:, 2, :3], -np.log(np.exp(-z[:, :2, :3]).mean(1)), rtol=0, atol=1e-8
    )
    hit = z[:, :, 3:6]
    em = hit.all(2)
    intact = em[:, :3].any(1)
    pos = em[:, 3:8].any(1)
    neg = em[:, 8:].any(1)
    out = dict(
        intact=int(intact.sum()),
        new=int((pos & ~intact).sum()),
        unique=int((pos & ~intact & ~neg).sum()),
        token_oracle=int(hit[:, :8].any(1).all(1).sum()),
        negative_new=int((neg & ~intact).sum()),
    )
    out["passes"] = out["new"] >= 3 and out["unique"] >= 1
    names = [
        "base",
        "donor",
        "mean",
        *[f"{s}{h}" for s in ["positive", "negative"] for h in cfg["bank"]],
    ]
    rows = ["path,day,slash,month,em,rescue,harm,new,nll,ppl,distinct_first"]
    for i, name in enumerate(names):
        m = z[:, i, :3].mean()
        h = em[:, i]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        *hit[:, i].sum(0).astype(int),
                        h.sum(),
                        (h & ~em[:, 0]).sum(),
                        (~h & em[:, 0]).sum(),
                        (h & ~intact).sum(),
                        m,
                        np.exp(m),
                        len(np.unique(z[:, i, 6])),
                    ],
                )
            )
        )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
