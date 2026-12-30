import sys, json, resource, time, runpy, hashlib
from pathlib import Path
import numpy as np
import torch as t

sys.path.insert(0, "../212")
from dates import tables
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    path = "/tmp/SmolLM2-135M"
    tok = Tokenizer.from_file(path + "/tokenizer.json")

    def ids(x):
        return tok.encode(x, add_special_tokens=False).ids

    pairs = [
        p
        for g in tables(json.loads(Path("config.yaml").read_text()))["pair_test"]
        for p in g
    ]
    assert all(ids(q + y) == ids(q) + ids(y) and len(ids(y)) == 6 for q, y in pairs)
    x = t.tensor([ids(q) for q, y in pairs])
    m = (
        LlamaForCausalLM.from_pretrained(
            path, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    sha = fp(m)
    out = []
    assert sha == json.loads(Path("../215/smol.json").read_text())["frozen"]
    root = (
        Path("/tmp")
        / hashlib.sha256(
            Path(__file__).read_bytes()
            + x.numpy().tobytes()
            + sha.encode()
            + t.__version__.encode()
        ).hexdigest()
    )
    root.mkdir(exist_ok=True)
    for i, b in enumerate(x.split(48)):
        p = root / f"{i}.npy"
        if p.exists():
            out.append(t.from_numpy(np.load(p)))
            continue
        cache = None
        pred = []
        for _ in range(6):
            z = m.model(b, past_key_values=cache, use_cache=True)
            cache = z.past_key_values
            b = m.lm_head(z.last_hidden_state[:, -1]).argmax(1, keepdim=True)
            pred.append(b)
        out.append(t.cat(pred, 1))
        np.save(root / "tmp.npy", out[-1].numpy())
        (root / "tmp.npy").replace(p)
        print(i, flush=True)
    assert fp(m) == sha
    np.savetxt(
        "smol.csv",
        t.cat([t.tensor([ids(y) for q, y in pairs]), t.cat(out)], 1).numpy(),
        delimiter=",",
        fmt="%d",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                frozen=sha,
                updated=0,
                params=sum(p.numel() for p in m.parameters()),
                length=x.shape[1],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
