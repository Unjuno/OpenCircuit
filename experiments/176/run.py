import json, sys, time, resource
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def ceiling(hit):
    return hit.prod(1).max(1), hit.max(2).prod(1)


def rank(events, scores):
    out = dict(count=int(events.sum()))
    if 0 < out["count"] < len(events):
        out.update(
            auc=roc_auc_score(events, scores),
            ap=average_precision_score(events, scores),
        )
    return out


def report():
    src = Path("../175")
    x = np.loadtxt(src / "test.csv", delimiter=",", skiprows=1).reshape(288, 3, 23)
    lock = json.loads((src / "lock.json").read_text())
    pred = (x[:, :, 14:] @ lock["coef"] + lock["bias"]).ravel()
    hit = x[:, :, 11:13]
    item, token = ceiling(hit)
    assert (item <= token).all()
    loss = x[:, :, 4:6]
    il = loss.mean(1).min(1)
    tl = loss.min(2).mean(1)
    assert (tl <= il + 1e-12).all()
    diff = np.diff(hit, axis=2).ravel()
    book = (token - item).reshape(24, 12).mean(1)
    draws = np.random.default_rng(17601).integers(24, size=(20000, 24))
    out = dict(
        item_em=int(item.sum()),
        token_em=int(token.sum()),
        extra=int((token - item).sum()),
        item_nll=il.mean(),
        token_nll=tl.mean(),
        rescue=rank(diff > 0, pred),
        harm=rank(diff < 0, -pred),
        extra_rate_ci=np.quantile(book[draws].mean(1), [0.025, 0.975]).tolist(),
    )
    rows = ["item_em,token_em,item_nll,token_nll"]
    rows.extend(",".join(map(str, r)) for r in zip(item, token, il, tl))
    return {
        "summary.json": json.dumps(out, indent=2) + "\n",
        "results.csv": "\n".join(rows) + "\n",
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
                updated=0,
                model_passes=0,
            )
        )
    )
