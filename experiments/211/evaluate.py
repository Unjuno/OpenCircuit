import sys
from fit import load, counts, score, policies, fit, json, np, Path
from sklearn.metrics import roc_auc_score, average_precision_score


def report():
    env = json.loads(Path("environment.json").read_text())
    assert (
        env["updated"] == 0
        and env["frozen"]
        == json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    )
    lock = json.loads(Path("lock.json").read_text())
    replay = fit()
    rows = ["split,policy,lookup,cross,balanced,taken,rescue,harm"]
    out = dict(selected=lock["selected"], advance=lock["advance"])
    for key in out:
        assert lock[key] == replay[key]
    for split in ["train", "cal", "val"]:
        f, h = load(split)
        idx = np.arange(len(f)) % 4 != 0
        gates = policies(f, lock["models"])
        for k, t in policies(f, replay["models"]).items():
            np.testing.assert_array_equal(t, gates[k])
        gates.update(parser=idx, always=np.ones(len(f), bool))
        for k, t in gates.items():
            total, a, b = counts(h, t)
            d = np.where(t, h[:, 1], h[:, 0]).astype(int) - h[:, 0]
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            split,
                            k,
                            a,
                            b,
                            total / (len(h) * 1.5),
                            t.sum(),
                            (d > 0).sum(),
                            (d < 0).sum(),
                        ],
                    )
                )
            )
        if split == "val":
            for k in ["A", "B", "C"]:
                s = score(f, lock["models"], k)
                for label, filter_, y, p in [
                    ("cross_rescue", idx, h[:, 1] & ~h[:, 0], s),
                    ("lookup_harm", ~idx, h[:, 0] & ~h[:, 1], -s),
                ]:
                    out[k + "_" + label] = [
                        roc_auc_score(y[filter_], p[filter_]),
                        average_precision_score(y[filter_], p[filter_]),
                    ]
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
