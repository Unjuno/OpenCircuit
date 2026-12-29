from pathlib import Path
import json, sys
import numpy as np


def evaluate():
    s = np.loadtxt("screen.csv", delimiter=",")
    a = np.loadtxt("results.csv", delimiter=",", skiprows=1)
    assert s.shape == (64, 270) and a.shape == (128, 6)
    assert np.isfinite(a).all() and np.isin(a[:, ::2], [0, 1]).all()
    assert np.all((s >= 0) & (s <= 1.00001))
    head = int(s.astype(np.float32).mean(0).argmax())
    control = head // 3 * 3 + (head + 1) % 3
    out = dict(selected=head, control=control)
    idx = np.random.default_rng(4301).integers(128, size=(20000, 128))
    for i, name in enumerate(["intact", "selected_deletion", "control_deletion"]):
        h = a[:, 2 * i].astype(bool)
        y = a[:, 2 * i + 1]
        delta = a[:, 3] - y
        out[name] = dict(
            hits=int(h.sum()),
            losses=int((~h & (a[:, 0] == 1)).sum()),
            rescues=int((h & (a[:, 0] == 0)).sum()),
            mean_nll=float(y.mean()),
            sensitivity=None if not i else float(s[:, [0, head, control][i]].mean()),
        )
        if i != 1:
            out[name]["selected_minus_this"] = dict(
                estimate=float(delta.mean()),
                ci=np.quantile(delta[idx].mean(1), [0.0125, 0.9875]).tolist(),
            )
    out["passed"] = out["intact"]["hits"] > out["selected_deletion"]["hits"] and all(
        out[k]["selected_minus_this"]["ci"][0] > 0
        for k in ["intact", "control_deletion"]
    )
    return out


if __name__ == "__main__":
    result = evaluate()
    if "--save" in sys.argv:
        Path("summary.json").write_text(json.dumps(result, indent=2))
    assert json.loads(Path("summary.json").read_text()) == result
    assert (
        json.loads(Path("environment.json").read_text())["frozen"]
        == json.loads(Path("../27/environment.json").read_text())["frozen"][0]
    )
    print(result)
