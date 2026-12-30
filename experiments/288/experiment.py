from design import *
import sys, time, resource, hashlib

sys.path.insert(0, "../212")
import torch as t, runpy
from transformers import GPTNeoXForCausalLM
from tokenizers import Tokenizer


def models():
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][:1]
    tok = lambda n: Tokenizer.from_file("/tmp/" + n + "/tokenizer.json").get_vocab(
        False
    )
    assert tok("14") == tok("31")
    nets = [
        GPTNeoXForCausalLM.from_pretrained(
            "/tmp/14", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    ]
    assert list(map(fp, nets)) == expected
    return nets, fp, expected


def metrics(logits, y):
    gold = logits.gather(-1, y[..., None]).squeeze(-1)
    nll = logits.logsumexp(-1) - gold
    alt = logits.scatter(-1, y[..., None], -t.inf).amax(-1)
    return t.stack([gold - alt, nll], -1)


@t.no_grad()
def batch(m, b, i):
    cache = m.gpt_neox(b[:, :25], use_cache=True).past_key_values
    out = []
    for z in masks(i):
        hooks = []

        def hook(v):
            g = t.tensor(v, dtype=t.float32).repeat_interleave(
                m.config.hidden_size // 4
            )
            return lambda module, args: (args[0] * g,)

        for layer, v in zip(m.gpt_neox.layers, z):
            if (v != 1).any():
                hooks.append(layer.attention.dense.register_forward_pre_hook(hook(v)))
        try:
            state = m.gpt_neox(b[:, 25:28], past_key_values=cache, use_cache=True)
            out.append(metrics(m.embed_out(state.last_hidden_state), b[:, 26:]))
        finally:
            for h in hooks:
                h.remove()
            cache.crop(25)
    return t.stack(out, 1).flatten(1).numpy()


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    nets, fp, expected = models()
    x = np.loadtxt("../268/tables.csv", delimiter=",", dtype=int)
    for i, m in enumerate(nets):
        key = hashlib.sha256(
            Path(__file__).read_bytes()
            + x.tobytes()
            + masks(i).tobytes()
            + str((expected[i], t.__version__)).encode()
        ).hexdigest()
        root = Path("/tmp") / key
        root.mkdir(exist_ok=True)
        rows = []
        for j, b in enumerate(t.tensor(x).split(16)):
            f = root / f"{j}.npy"
            if not f.exists():
                np.save(root / "tmp.npy", batch(m, b, i))
                (root / "tmp.npy").replace(f)
            rows.append(np.load(f))
        np.savetxt(f"metrics{i}.csv", np.vstack(rows), delimiter=",", fmt="%.9g")
    assert list(map(fp, nets)) == expected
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
