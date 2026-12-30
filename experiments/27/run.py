import hashlib, json, time, resource
from pathlib import Path
import torch as t
import numpy as np
import transformers
from transformers import LlamaForCausalLM
from prompts import paths, data


def fingerprint(m):
    h = hashlib.sha256()
    for p in m.state_dict().values():
        h.update(p.numpy().tobytes())
    return h.hexdigest()


def capture(m, args, out):
    if out.ndim == 3:
        saved[m] = out[:, -2:].clone()
        if isinstance(m, transformers.models.llama.modeling_llama.LlamaRMSNorm):
            saved["residual"] = args[0][:, -2:].clone()


saved = {}


def states(m, x):
    h = m.model(x, use_cache=False).last_hidden_state[:, -2:]
    assert t.equal(h, saved[m.model.norm])
    return h, saved["residual"], saved[m.model.layers[-1].mlp]


def score(models, x, means, bank, ids):
    h = [states(m, x) for m in models]
    logits = [m.lm_head(z[0]) for m, z in zip(models, h)]
    preds = [l.argmax(-1) for l in logits] + [sum(logits).argmax(-1)]
    for i, m in enumerate(models):
        other = 1 - i
        _, r, update = h[i]
        for alt in [h[other][2], 0, means[other], bank[other][ids]]:
            patched = m.model.norm(r + 0.5 * (alt - update))
            preds.append((m.lm_head(patched) + logits[other]).argmax(-1))
    return t.stack(preds, 1)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    rows = t.tensor(data())
    models = [
        LlamaForCausalLM.from_pretrained(
            path, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
        for path in paths
    ]
    before = list(map(fingerprint, models))
    for m in models:
        m.model.norm.register_forward_hook(capture)
        m.model.layers[-1].mlp.register_forward_hook(capture)
    bank = [t.cat([states(m, x)[2] for x in rows[:256, :18].split(16)]) for m in models]
    means = [b.mean(0) for b in bank]
    ids = t.randint(
        256, (160,), generator=t.Generator().manual_seed(27)
    ).repeat_interleave(8)
    key = hashlib.sha256(
        Path(__file__).read_bytes()
        + rows.numpy().tobytes()
        + str((before, t.__version__, transformers.__version__)).encode()
    ).hexdigest()
    cache = Path("/tmp") / key
    cache.mkdir(exist_ok=True)
    chunks = []
    for i, x in enumerate(rows[256:].split(16)):
        f = cache / f"{i}.npy"
        if not f.exists():
            pred = score(models, x[:, :18], means, bank, ids[i * 16 : i * 16 + 16])
            if not i:
                altered = x[:, :18].clone()
                altered[:, 17] = 0
                assert t.equal(
                    pred[:, :, 0],
                    score(models, altered, means, bank, ids[:16])[:, :, 0],
                )
            np.save(cache / "tmp.npy", (pred == x[:, None, 17:]).all(2).numpy())
            (cache / "tmp.npy").replace(f)
        chunks.append(np.load(f))
        print(i, flush=True)
    assert list(map(fingerprint, models)) == before
    names = ["base", "instruct", "mean"] + [
        receiver + "_" + arm
        for receiver in ("base", "instruct")
        for arm in ("swap", "attenuation", "constant", "unrelated")
    ]
    np.savetxt(
        "audit.csv",
        np.concatenate(chunks),
        fmt="%d",
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=before,
                cache=key,
                seconds=time.monotonic() - start,
                parameters=[sum(p.numel() for p in m.parameters()) for m in models],
                peak_kib=resource.getrusage(0).ru_maxrss,
                torch=t.__version__,
                transformers=transformers.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
