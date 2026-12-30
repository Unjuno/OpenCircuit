import resource, time, runpy, sys, json, copy
from pathlib import Path
import numpy as np
import torch as t
from transformers import GPTNeoXForCausalLM
from slice_head import PromptHead
from sklearn.linear_model import LogisticRegression


def shuffle(w, b, seed):
    d = len(w) // 2
    idx = t.cat(
        [t.arange(d), d + t.randperm(d, generator=t.Generator().manual_seed(seed))]
    )
    return w[idx], b[idx]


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
    rows = t.cat([source["train"](s)[:, :36] for s in ["train", "cal", "slice"]])
    scores = []
    params = []
    for seed in range(-1, 10):
        h = copy.deepcopy(head)
        if seed >= 0:
            h.w, h.b = shuffle(head.w, head.b, seed)
        f = t.cat([h(x) for x in rows.split(24)]).double().numpy()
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
            dict(seed=seed, weights=w.tolist(), bias=b, iterations=int(m.n_iter_[0]))
        )
    assert fingerprint(model) == expected
    np.savetxt("scores.csv", np.column_stack(scores), delimiter=",", fmt="%.17g")
    Path("models.json").write_text(json.dumps(params, indent=2))
    Path("environment.json").write_text(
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
