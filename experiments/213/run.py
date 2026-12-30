import time, resource, sys, json, runpy, hashlib
from pathlib import Path
import torch as t
import numpy as np
from transformers import GPTNeoXForCausalLM

sys.path.insert(0, "../212")


def greedy(models, x):
    caches = [None] * len(models)
    ids = []
    for _ in range(3):
        probs = []
        for i, m in enumerate(models):
            state = m.gpt_neox(x, past_key_values=caches[i], use_cache=True)
            caches[i] = state.past_key_values
            probs.append(
                m.embed_out(state.last_hidden_state[:, -1]).double().softmax(-1)
            )
        x = sum(probs).argmax(-1, keepdim=True)
        ids.append(x)
    return t.cat(ids, 1)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    s = runpy.run_path("../207/run.py")
    nets = [
        GPTNeoXForCausalLM.from_pretrained(
            f"/tmp/{i}", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for i in [14, 70]
    ]
    fingerprint = s["source"]["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    assert list(map(fingerprint, nets)) == expected

    assert json.loads(Path("../211/lock.json").read_text())["advance"]
    splits = ["event_test"]
    for split in splits:
        rows = s["train"](split)
        key = hashlib.sha256(
            rows.numpy().tobytes() + str((expected, t.__version__)).encode()
        )
        for file in [
            __file__,
            "../212/dates.py",
            "../212/original.py",
            "config.yaml",
            "../206/summary.json",
            "../207/run.py",
        ]:
            key.update(Path(file).read_bytes())
        cache = Path("/tmp") / key.hexdigest()
        cache.mkdir(exist_ok=True)
        out = []
        for i, r in enumerate(rows.split(24)):
            f = cache / f"{i}.npy"
            if not f.exists():
                pred = t.cat(
                    [greedy(models, r[:, :36]) for models in [nets[1:], nets]], 1
                )
                np.save(cache / "tmp.npy", t.column_stack([r[:, 36:], pred]).numpy())
                (cache / "tmp.npy").replace(f)
            out.append(np.load(f))
        np.savetxt(split + ".csv", np.vstack(out), delimiter=",", fmt="%.12g")
        print(split, cache, flush=True)
    assert list(map(fingerprint, nets)) == expected
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                frozen=expected,
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
