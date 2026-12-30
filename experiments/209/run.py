import resource, time, runpy, sys, json, copy
from pathlib import Path
import numpy as np
import torch as t
from transformers import GPTNeoXForCausalLM
from slice_head import PromptHead
from sklearn.linear_model import LogisticRegression


def shuffle(w, b, seed, joint=False):
    d = len(w) // 2
    assert d == 64
    p = t.cat(
        [t.arange(16), 16 + t.randperm(48, generator=t.Generator().manual_seed(seed))]
    )
    idx = t.cat([p if joint else t.arange(d), d + p])
    return w[idx], b[idx]


def features(head, rows, seed, joint=False):
    h = copy.deepcopy(head)
    if seed >= 0:
        h.w, h.b = shuffle(head.w, head.b, seed, joint)
    return t.cat([h(x) for x in rows.split(24)]).double().numpy()


def prob(f, m):
    return 1 / (1 + np.exp(-np.clip(f @ m["weights"] + m["bias"], -100, 100)))


def calibrate(a, hit):
    def key(t):
        take = a >= t
        y = np.where(take, hit[:, 1], hit[:, 0]).reshape(-1, 4)
        return 3 * y[:, 0].sum() + y[:, 1:].sum(), -take.sum(), t

    return max(np.arange(1, 20) / 20, key=key)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    source = runpy.run_path("../207/run.py")
    model = (
        GPTNeoXForCausalLM.from_pretrained(
            "/tmp/70", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    fingerprint = source["source"]["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][2]
    assert fingerprint(model) == expected
    head = PromptHead(model.gpt_neox, source["alphabet"]()).eval()
    rows = t.cat([source["train"](s)[:, :36] for s in ["train", "cal"]])
    assert model.gpt_neox.layers[0].attention.rotary_ndims == 16
    c = np.loadtxt("../199/cal_compact.csv", delimiter=",")
    hit = (c[:, :2] == c[:, 3:5]).all(1)[:, None] & (c[:, 2, None] == c[:, 5:7])
    scores = []
    params = []
    for seed in range(-1, 10):
        f = features(head, rows, seed)
        a = f[:960]
        mean = a.mean(0)
        sd = a.std(0).clip(1e-7)
        m = LogisticRegression(C=1, tol=1e-8, max_iter=500).fit(
            (a - mean) / sd, np.arange(960) % 4 != 0
        )
        w = m.coef_[0] / sd
        b = m.intercept_[0] - w @ mean
        scores.append(1 / (1 + np.exp(-np.clip(f[960:] @ w + b, -100, 100))))
        params.append(
            dict(
                seed=seed,
                threshold=calibrate(scores[-1], hit),
                weights=w.tolist(),
                bias=b,
                iterations=int(m.n_iter_[0]),
            )
        )
    assert fingerprint(model) == expected
    np.savetxt("cal.csv", np.column_stack(scores), delimiter=",", fmt="%.17g")
    Path("models.json").write_text(json.dumps(params, indent=2))
    Path("fit_environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                donor_updates=0,
                frozen=expected,
                torch=t.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
