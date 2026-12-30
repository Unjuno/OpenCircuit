from pathlib import Path
import json, time, resource
import numpy as np
from dates import dates, conditions


def bounds(h):
    pairs = h[:, :, 0, None] & h[:, None, :, 1:].all(3)
    return [
        int(h.all(2).any(1).sum()),
        int(pairs.sum(0).max()),
        int(pairs.any((1, 2)).sum()),
        int(h.any(1).all(1).sum()),
    ]


def report():
    cfg = json.loads(Path("config.yaml").read_text())
    z = np.loadtxt("../191/train.csv", delimiter=",", skiprows=1).reshape(120, 6, 13, 9)
    hits = z[:, :, :, 3:6].astype(bool)
    rows = ["support,order,bank,fixed_union,best_global_pair,pair_union,token_union"]
    banks = {
        "intact": [0, 1, 2],
        "positive": list(range(8)),
        "negative": [0, 1, 2, *range(8, 13)],
    }
    for k, (s, o) in enumerate(conditions):
        for key, idx in banks.items():
            r = bounds(hits[:, k][:, idx])
            rows.append(",".join(map(str, [s, o, key, *r])))
    pos, neg = [bounds(hits[:, 4][:, banks[name]]) for name in ["positive", "negative"]]
    months = json.loads(Path("months.json").read_text())
    distract = []
    for p, y in list(dates(19001))[4::6]:
        same = [
            line[-2:]
            for line in p.splitlines()[:-1]
            if line.endswith(y.strip()[:2] + "/" + line[-2:])
        ]
        assert len(same) == 1 and same[0] != y[-2:]
        distract.append(months[same[0]])
    out = dict(passes=pos[3] - pos[0] >= cfg["minimum"] and pos[3] > neg[3])
    for j, name in enumerate(["base", "donor", "mean"]):
        copied = z[:, 4, j, 8] == distract
        first = hits[:, 4, j, 0]
        out[name] = dict(
            row_completion=int(copied.sum()),
            first_hit=int(first.sum()),
            completion_given_first_hit=int((copied & first).sum()),
        )
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    start = time.monotonic()
    for f, s in report().items():
        Path(f).write_text(s)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                model_passes=0,
                updates=0,
            )
        )
    )
