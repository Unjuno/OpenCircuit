from data import pairs, Path, json
import numpy as np
import torch as t
from slice_head import PromptHead
from tokenizers import Tokenizer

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
    q = [
        q
        for k in ["grad_train", "risk_train", "risk_cal", "risk_val"]
        for q, _ in pairs(k)
    ]
    x = t.tensor([tok.encode(s, add_special_tokens=False).ids for s in q])
    y = np.array([not repeated(s) for s in q])
    a = PromptHead(m.gpt_neox, x[:128].unique().tolist()).eval()
    f = t.cat([a(b) for b in x[128:].split(64)]).double().numpy()
    cfg = json.loads(Path("../220/gates.json").read_text())
    gate = cfg["models"][0]
    assert fp(m) == sha == cfg["sha"]
    logits = f @ gate["weights"] + gate["bias"]
    np.savetxt("donor.csv", np.column_stack([y[128:], logits]), delimiter=",")
    Path("donor.json").write_text(
        json.dumps(
            dict(
                sha=sha,
                updated=0,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
