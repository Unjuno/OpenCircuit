from pathlib import Path
import numpy as np
import json, sys


def main():
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"]
    )
    a = np.loadtxt("audit.csv", delimiter=",", skiprows=1)
    assert (
        a.shape == (144, 14)
        and np.isin(a[:, :13], [0, 1]).all()
        and np.isfinite(a).all()
    )
    cut = json.loads(Path("../97/summary.json").read_text())["threshold"]
    active = a[:, 13].astype(np.float32) > np.float32(cut)

    def add_gate(x):
        return np.column_stack([x, np.where(active, x[:, 4], x[:, 1])]).astype(bool)

    hit = add_gate(a[:, :5])
    copy = add_gate(a[:, 5:10])
    assert (
        np.array_equal(hit[:, 5], a[:, 12])
        and (np.diff(a[:, 10:13], axis=1) <= 0).all()
    )
    assert (a[2::3, 13] >= a[1::3, 13]).all()
    hit = hit.reshape(48, 3, 6)
    copy = copy.reshape(48, 3, 6)
    assert (
        np.array_equal(hit[:, 0], copy[:, 0]) and not (hit[:, 1:] & copy[:, 1:]).any()
    )
    idx = np.random.default_rng(11701).integers(12, size=(20000, 12))
    primary = hit[:, ::2]
    y = primary[:, :, 5]
    csv = "method,valid_hits,first_hits,selected_hits,first_false,selected_false,gate_wins,gate_losses,novel_primary\n"
    ci = {}
    for j, k in enumerate(["base", "instruct", "mix", "self", "transfer", "gate"]):
        b = primary[:, :, j]
        if j < 3:
            delta = (y.astype(int) - b).reshape(12, 8).mean(1)
            ci[k] = np.quantile(delta[idx].mean(1), [0.025 / 3, 1 - 0.025 / 3]).tolist()
        csv += (
            ",".join(
                map(
                    str,
                    [
                        k,
                        *hit[:, :, j].sum(0),
                        *copy[:, 1:, j].sum(0),
                        (y & ~b).sum(),
                        (~y & b).sum(),
                        (b & ~primary[:, :, :2].any(2)).sum(),
                    ],
                )
            )
            + "\n"
        )
    errors = copy[:, 2].sum(0)
    out = dict(
        intervals=ci,
        selected=active.reshape(-1, 3).sum(0).tolist(),
        prefixes=a[:, 10:13].astype(int).reshape(48, 3, 3).sum(0).tolist(),
        passed=bool(
            min(v[0] for v in ci.values()) > 0
            and errors[5] <= errors[1]
            and errors[5] < errors[4]
        ),
    )
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(out, indent=2))
        Path("results.csv").write_text(csv)
    assert (
        json.loads(Path("summary.json").read_text()) == out
        and Path("results.csv").read_text() == csv
    )
    print(out, csv)


if __name__ == "__main__":
    main()
