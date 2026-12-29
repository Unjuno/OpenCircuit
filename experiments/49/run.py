import json, hashlib, time, resource, runpy
from pathlib import Path
import numpy as np
import torch as t
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer

p = runpy.run_path("../43/run.py")
base = p["path"]


def logits(model, x, head=None):
    h = None
    if head is not None:
        h = model.model.layers[head // 9].self_attn.o_proj.register_forward_pre_hook(
            p["mask"](head % 9)
        )
    try:
        return model.lm_head(model.model(x, use_cache=False).last_hidden_state[:, -2:])
    finally:
        if h is not None:
            h.remove()


def fingerprint(m):
    sha = hashlib.sha256()
    for v in m.state_dict().values():
        sha.update(v.numpy().tobytes())
    return sha.hexdigest()


def score(models, r, c):
    a, b = models
    x = r[:, :18]
    u, v = logits(a, x), logits(b, x)
    outputs = [v, u, (u + v) / 2]
    for name in ["selected"]:
        outputs.append(v + c["scale"] * (u - logits(a, x, c[name])))
    metrics = []
    for z in outputs:
        hit = (z.argmax(-1) == r[:, 17:]).all(1)
        nll = -z.log_softmax(-1).gather(-1, r[:, 17:, None]).reshape(-1, 2).mean(1)
        metrics.extend([hit.float(), nll])
    for z in [outputs[0], outputs[3]]:
        a = z[:, 0].log_softmax(-1).topk(2).values
        metrics.extend([a[:, 0], a[:, 0] - a[:, 1]])
    return t.stack(metrics, 1)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    c = json.loads(Path("config.yaml").read_text())
    n = c["fit"] + c["validation"] + c["test"]
    rows = p["tables"](c["seed"], n)

    def draws(seed, n):
        rng = np.random.default_rng(seed)
        return {
            tuple(sorted(zip(*(rng.choice(16, 3, replace=False) for _ in range(3)))))
            for _ in range(n)
        }

    assert not draws(4301, 192) & draws(c["seed"], n)
    assert not draws(4401, 128) & draws(c["seed"], n)
    assert not draws(4701, 128) & draws(c["seed"], n)
    assert not draws(4801, 512) & draws(c["seed"], n)
    paths = [base + "-Instruct", base]
    tok, other = [Tokenizer.from_file(path + "/tokenizer.json") for path in paths]
    assert tok.get_vocab(False) == other.get_vocab(False)
    assert all(
        other.encode(tok.decode(r.tolist()), add_special_tokens=False).ids == r.tolist()
        for r in rows
    )
    models = [
        LlamaForCausalLM.from_pretrained(
            path, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for path in paths
    ]
    hashes = json.loads(Path("../27/environment.json").read_text())["frozen"]
    assert list(map(fingerprint, models)) == hashes[::-1]
    cache = (
        Path("/tmp")
        / hashlib.sha256(
            Path(__file__).read_bytes()
            + Path("../43/run.py").read_bytes()
            + rows.numpy().tobytes()
            + str((c, hashes, t.__version__)).encode()
        ).hexdigest()
    )
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(c["batch"])):
        f = cache / f"{i}.npy"
        if not f.exists():
            values = score(models, r, c)
            if i == 0:
                changed = r.clone()
                changed[:, 17] = 0
                assert t.equal(values[:, 8:], score(models, changed, c)[:, 8:])
            np.save(cache / "tmp.npy", values.numpy())
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(fingerprint, models)) == hashes[::-1]
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        delimiter=",",
        header="base,nll_base,instruct,nll_instruct,mean,nll_mean,selected,nll_selected,base_logp,base_gap,transfer_logp,transfer_gap",
        comments="",
        fmt="%.10g",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=hashes,
                cache=str(cache),
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(0).ru_maxrss,
                torch=t.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
