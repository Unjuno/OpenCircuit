from data import pairs, Path, json
import numpy as np
import torch as t
from slice_head import PromptHead
from tokenizers import Tokenizer
from sklearn.linear_model import LogisticRegression
from transformers import GPTNeoXForCausalLM
import runpy, time, resource


def repeated(q):
    key = q.splitlines()[-1].split(" maps to")[0]
    return key in [line.split(" maps to")[0] for line in q.splitlines()[:-1]]


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(2)
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    m = (
        GPTNeoXForCausalLM.from_pretrained(
            "/tmp/14", local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    sha = fp(m)
    assert sha == json.loads(Path("../215/environment.json").read_text())["frozen"]
    q = [q for k in ["grad_train", "transfer"] for q, _ in pairs(k)]
    x = t.tensor([tok.encode(s, add_special_tokens=False).ids for s in q])
    y = np.array([not repeated(s) for s in q])
    a = PromptHead(m.gpt_neox, x[:128].unique().tolist()).eval()
    d = a.w.shape[0] // 2
    r = m.config.rotary_pct
    j = int(d * r)
    out = []
    models = []
    w0 = a.w.clone()
    b0 = a.b.clone()
    for seed in range(22101, 22111):
        for joint in [False, True]:
            index = np.arange(2 * d)
            perm = np.random.default_rng(seed).permutation(np.arange(j, d))
            index[d + j :] = d + perm
            if joint:
                index[j:d] = perm
            a.w.copy_(w0[index])
            a.b.copy_(b0[index])
            f = t.cat([a(b) for b in x.split(64)]).double().numpy()
            mu = f[:128].mean(0)
            sd = f[:128].std(0).clip(1e-8)
            clf = LogisticRegression(class_weight="balanced", C=1, tol=1e-9).fit(
                (f[:128] - mu) / sd, y[:128]
            )
            w = clf.coef_[0] / sd
            models.append(
                dict(
                    weights=w.tolist(),
                    bias=float(clf.intercept_[0] - mu @ w),
                    iterations=int(clf.n_iter_[0]),
                )
            )
            out.append(f @ w + models[-1]["bias"])
    assert fp(m) == sha
    np.savetxt("scores.csv", np.column_stack([y, *out]), delimiter=",", fmt="%.12g")
    Path("gates.json").write_text(
        json.dumps(
            dict(
                models=models,
                sha=sha,
                length=x.shape[1],
                rotary=j,
                scalars=sum(z.numel() for z in [a.emb, a.w, a.b, *a.norm.parameters()]),
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
