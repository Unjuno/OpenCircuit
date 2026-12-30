import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM
from intervention import remove_head
from dates import dates
from transformers import GPTNeoXForCausalLM

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


methods = ["donor", "base", "mean", "mask5", "mask6", "mask7", "positive", "reverse"]
assert json.loads(Path("../194/lock.json").read_text()) == 6


def train():
    a, b = [Tokenizer.from_file(f"/tmp/{i}/tokenizer.json") for i in [14, 70]]
    assert a.get_vocab(False) == b.get_vocab(False)
    rows = []
    for q, answer in dates(cfg["seed"]):
        ids = a.encode(q + answer, add_special_tokens=False).ids
        assert ids == b.encode(q + answer, add_special_tokens=False).ids
        assert ids[:-3] == a.encode(q, add_special_tokens=False).ids
        assert a.decode(ids[-3:]) == answer
        distractor = [
            line[-2:]
            for line in q.splitlines()[:-1]
            if line.split("=> ")[1][:2] == answer[1:3]
        ]
        assert len(distractor) == 1 and distractor[0] != answer[-2:]
        rows.append(ids + [a.token_to_id(distractor[0])])
    return t.tensor(rows)


def score(model, r):
    donor, base = model

    def logits(m):
        return m.embed_out(
            m.gpt_neox(r[:, :38], use_cache=False).last_hidden_state[:, -3:]
        ).double()

    u, v = logits(donor), logits(base)
    mix = t.logaddexp(u.log_softmax(-1), v.log_softmax(-1)) - np.log(2)
    masked = []
    for h in cfg["bank"]:
        handle = donor.gpt_neox.layers[
            h // 4
        ].attention.dense.register_forward_pre_hook(remove_head(h % 4))
        try:
            a = logits(donor)
        finally:
            handle.remove()
        t.testing.assert_close(a[:, :2], u[:, :2], rtol=0, atol=1e-5)
        masked.append(a)
    delta = cfg["scale"] * (u - masked[1])
    cols = []
    for z in [u, v, mix, *masked, v + delta, v - delta]:
        pred = z.argmax(-1)
        cols.extend(
            [
                -z.log_softmax(-1).gather(2, r[:, 36:39, None]).squeeze(2),
                pred == r[:, 36:39],
                (pred[:, 2] == r[:, 39])[:, None],
            ]
        )
    return t.cat(cols, 1).numpy()


@t.no_grad()
def main():
    split = "test"
    names = [
        f"{m}_{s}"
        for m in methods
        for s in ["loss1", "loss2", "loss3", "day", "slash", "month", "copied"]
    ]
    start = time.monotonic()
    t.set_num_threads(3)
    rows = train()
    assert rows.shape == (288, 40), rows.shape
    model = [
        GPTNeoXForCausalLM.from_pretrained(
            f"/tmp/{i}", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for i in [14, 70]
    ]
    fingerprint = source["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    assert list(map(fingerprint, model)) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "intervention.py",
        "dates.py",
        "../194/lock.json",
        "original.py",
        "../164/choice.json",
        "../97/summary.json",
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
            np.save(
                cache / "tmp.npy",
                score(model, r),
            )
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(fingerprint, model)) == expected
    np.savetxt(
        split + ".csv",
        np.concatenate(out),
        fmt="%.17g",
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    Path(split + "_environment.json").write_text(
        json.dumps(
            dict(
                cache=str(cache),
                torch=t.__version__,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(0).ru_maxrss,
                frozen=expected,
                parameters=sum(p.numel() for m in model for p in m.parameters()),
                updated=0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
