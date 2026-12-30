import sys, time, resource, json
from contextlib import chdir
from pathlib import Path
from policy import donor

root = Path("../328").resolve()
sys.path.insert(0, str(root))
with chdir(root):
    from models import *
import torch as t
from transformers import GPT2LMHeadModel
from tokenizers import Tokenizer


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    assert manifest() == json.loads((root / "manifest.json").read_text())
    nets = [
        GPT2LMHeadModel.from_pretrained(
            p, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
        for p in paths()
    ]
    expected = json.loads((root / "environment.json").read_text())["frozen"]
    assert list(map(fp, nets)) == expected
    tok = Tokenizer.from_file(str(paths()[0] / "tokenizer.json"))
    raw = np.loadtxt(root / "generated.csv", delimiter=",", dtype=int).reshape(
        36, 5, 12
    )
    seen = set()
    rows = []
    for i, (a, _, _) in enumerate(panel()):
        q = tok.encode(prompt(a), add_special_tokens=False).ids
        if len(q) in seen:
            continue
        seen.add(len(q))
        x = t.tensor([q + r[:-1].tolist() for r in raw[i]])
        probs = [
            m.lm_head(m.transformer(x, use_cache=False).last_hidden_state[:, -12:])
            .double()
            .softmax(-1)
            for m in nets
        ]
        for j in range(5):
            after = False
            for k in range(12):
                d = donor(j, after)
                p = sum(probs) if d is None else probs[d]
                v = int(raw[i, j, k])
                rows.append([i, len(q), j, k, v, int(p[j, k].argmax())])
                after |= "," in tok.decode([v], skip_special_tokens=False)
    assert list(map(fp, nets)) == expected
    np.savetxt("audit.csv", rows, fmt="%d", delimiter=",")
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
