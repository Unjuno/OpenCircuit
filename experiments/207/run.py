import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from descriptor import describe
from slice_head import PromptHead

from intervention import remove_head
from dates import tables
from transformers import GPTNeoXForCausalLM

sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/SmolLM2-135M"


methods = ["donor", "mask5", "mask6", "mask7"]


def train(split):
    a, b = [Tokenizer.from_file(f"/tmp/{i}/tokenizer.json") for i in [14, 70]]
    assert a.get_vocab(False) == b.get_vocab(False)
    rows = []
    for q, answer in (row for group in tables(cfg)[split] for row in group):
        ids = a.encode(q + answer, add_special_tokens=False).ids
        assert ids == b.encode(q + answer, add_special_tokens=False).ids
        assert ids[:-3] == a.encode(q, add_special_tokens=False).ids
        assert a.decode(ids[-3:]) == answer
        rows.append(ids)
    return t.tensor(rows)


policies = json.loads(Path("../206/summary.json").read_text())[:2]
assert [m["head"] for m in policies] == [3, 27]


def alphabet():
    tok = Tokenizer.from_file("/tmp/14/tokenizer.json")
    return {
        token
        for i in range(1, 13)
        for j in range(13, 29)
        for token in tok.encode(
            f"{i:02}-{j:02} => {j:02}/{i:02}\n", add_special_tokens=False
        ).ids
    }


def audit(net, head, x, policy):
    a = net.layers[0]
    h = net.embed_in(x)
    n = x.shape[1]
    pos = t.arange(n)[None]
    mask = t.triu(t.full((n, n), -t.inf), diagonal=1)[None, None]
    _, weights = a.attention(
        a.input_layernorm(h),
        attention_mask=mask,
        position_embeddings=net.rotary_emb(h, pos),
        output_attentions=True,
    )
    ref = describe(weights[:, 3:4])
    f = head(x)

    def prob(d):
        return t.sigmoid(
            d.double() @ t.tensor(policy["weights"], dtype=t.double) + policy["bias"]
        )

    score = prob(f)
    take = score >= policy["threshold"]
    assert t.equal(take, prob(ref) >= policy["threshold"])
    delta = (f - ref).abs().amax(1)
    assert delta.max() <= 1e-5
    return score, take, delta


def score(model, r):
    a, b, small, big = model
    q = r[:, :36].clone()
    p1, t1, e1 = audit(a.gpt_neox, small, q, policies[0])
    p2, t2, e2 = audit(b.gpt_neox, big, q, policies[1])

    def step(x):
        return a.embed_out(
            a.gpt_neox(x, use_cache=False).last_hidden_state[:, -1]
        ).argmax(1)

    x = q
    for _ in range(2):
        x = t.column_stack([x, step(x)])
    intact = step(x)

    def mask(take):
        def route(m, args):
            y = args[0].clone()
            y[take, -1, 64:96] = 0
            return (y,)

        hook = a.gpt_neox.layers[1].attention.dense.register_forward_pre_hook(route)
        try:
            return step(x)
        finally:
            hook.remove()

    masked = mask(t.ones_like(t2))
    live = mask(t2)
    assert t.equal(live, t.where(t2, masked, intact))
    return t.column_stack(
        [r[:, 36:39], x[:, -2:], intact, masked, p1, p2, e1, e2, live]
    ).numpy()


@t.no_grad()
def main():
    split = "slice"
    names = [
        "td",
        "ts",
        "tm",
        "day",
        "slash",
        "base",
        "masked",
        "small",
        "big",
        "err14",
        "err70",
        "live",
    ]
    start = time.monotonic()
    t.set_num_threads(3)
    rows = train(split)
    assert rows.shape == (4 * cfg["counts"][split], 39)
    model = [
        GPTNeoXForCausalLM.from_pretrained(
            f"/tmp/{i}", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for i in [14, 70]
    ]
    parts = [PromptHead(m.gpt_neox, alphabet()).eval() for m in model]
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
        "original.py",
        "../206/summary.json",
        "slice_head.py",
        "descriptor.py",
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
                score(model + parts, r),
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
                alphabet=len(alphabet()),
                slices=[
                    sum(v.numel() for k, v in p.state_dict().items() if k != "ids")
                    for p in parts
                ],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
