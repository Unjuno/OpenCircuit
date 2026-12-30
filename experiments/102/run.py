import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from intervention import mask

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


def data():
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    hashes = json.loads(Path("sources.json").read_text())
    rows = []
    for i in cfg["books"][4:]:
        f = Path(f"/tmp/books94/{i}.txt")
        assert hashlib.sha256(f.read_bytes()).hexdigest() == hashes[str(i)]
        text = f.read_text(encoding="utf-8-sig")
        body = (
            text.split("*** START OF", 1)[1].split("\n", 1)[1].split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        starts = np.linspace(len(ids) * 0.91, len(ids) * 0.98, 9, dtype=int)
        assert starts[0] > int(len(ids) * 0.9) + 23
        from prompts import matched

        for left, right in zip(starts[:-1], starts[1:]):
            rows.extend(matched(ids, left, right))
    assert len(set(map(tuple, rows))) == 320
    return t.tensor(rows)


def logits(m, x, head=None):
    handle = None
    if head is not None:
        handle = m.model.layers[head // 9].self_attn.o_proj.register_forward_pre_hook(
            mask(head)
        )
    try:
        return m.lm_head(m.model(x, use_cache=False).last_hidden_state[:, -3:])
    finally:
        if handle is not None:
            handle.remove()


def score(model, r):
    shown = logits(model, r[:, :9]).log_softmax(-1).gather(2, r[:, 7:10, None]).mean(1)
    x = r[:, :22]
    u = logits(model, x)
    v = logits(model, x[:, 10:])

    ref = r[:, 20:]
    base = u.log_softmax(-1).double()
    short = v.log_softmax(-1).double()
    out = [shown.double()]
    paths = [base, short, t.logaddexp(base, short) - np.log(2)]
    for h in (cfg["head"], cfg["neighbor"]):
        paths.append(
            (u + cfg["scale"] * (u - logits(model, x, h))).log_softmax(-1).double()
        )
    for lp in paths:
        out.extend(
            [lp.gather(2, ref.unsqueeze(2)).squeeze(2), (lp.argmax(2) == ref).all(1)]
        )
    return t.column_stack(out).numpy()


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    rows = data()
    model = (
        LlamaForCausalLM.from_pretrained(
            path, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    fingerprint = source["p"]["fingerprint"]
    expected = json.loads(Path("../27/environment.json").read_text())["frozen"][0]
    assert fingerprint(model) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "prompts.py",
        "intervention.py",
        "../82/run.py",
        "../82/ranking.py",
    ):
        key.update(Path(file).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(cfg["batch"])):
        f = cache / f"{i}.npy"
        if not f.exists():
            np.save(cache / "tmp.npy", score(model, r))
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert fingerprint(model) == expected
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        fmt="%.17g",
        delimiter=",",
        header="shown,base1,base2,base3,base_hit,short1,short2,short3,short_hit,mix1,mix2,mix3,mix_hit,self1,self2,self3,self_hit,adj1,adj2,adj3,adj_hit",
        comments="",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                cache=str(cache),
                torch=t.__version__,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(0).ru_maxrss,
                frozen=expected,
                parameters=sum(p.numel() for p in model.parameters()),
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
