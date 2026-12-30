import json, sys
from pathlib import Path
import numpy as np


def report():
    env = json.loads(Path("train_environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    z = np.loadtxt("train.csv", delimiter=",", skiprows=1).reshape(120, 74, 5)
    assert np.isfinite(z).all() and np.isin(z[:, :, 2:4], [0, 1]).all()
    old = np.loadtxt("../191/train.csv", delimiter=",", skiprows=1).reshape(
        120, 6, 13, 9
    )[:, 4, :2]
    np.testing.assert_array_equal(z[:, :2, 4], old[:, :, 8])
    np.testing.assert_allclose(z[:, :2, 0], -old[:, :, 2], atol=1e-4, rtol=0)
    names = [
        "base",
        "donor",
        *[f"{m}{h}" for h in range(24) for m in ["masked", "plus", "minus"]],
    ]
    rows = ["path,correct,copied,em,target_gain,distractor_change,rescue,harm"]
    prefix = old[:, :, 3:5].all(2)
    for i, name in enumerate(names):
        j = int(i == 1 or name.startswith("masked"))
        d = z[:, i] - z[:, j]
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        name,
                        *z[:, i, 2:4].sum(0).astype(int),
                        int(z[prefix[:, j], i, 2].sum()),
                        *d[:, :2].mean(0),
                        (d[:, 2] > 0).sum(),
                        (d[:, 2] < 0).sum(),
                    ],
                )
            )
        )
    h = int(z[:, 4::3, 0].mean(0).argmax())
    chosen = z[:, 4 + 3 * h]
    new = int(((chosen[:, 2] > 0) & prefix[:, 0] & (z[:, 0, 2] == 0)).sum())
    out = dict(
        head=h,
        new=new,
        passes=bool(
            new >= 3
            and chosen[:, 3].sum() < z[:, 0, 3].sum()
            and chosen[:, 0].mean() > z[:, 0, 0].mean()
        ),
    )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
        "lock.json": json.dumps(h),
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
