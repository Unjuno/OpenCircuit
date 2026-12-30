from run import (
    t,
    np,
    Path,
    json,
    runpy,
    time,
    resource,
    features,
    prob,
    PromptHead,
    GPTNeoXForCausalLM,
)
from intervention import remove_head
import hashlib


def rollout(m, x, take):
    def step():
        return m.embed_out(
            m.gpt_neox(x, use_cache=False).last_hidden_state[:, -1]
        ).argmax(1)

    for _ in range(2):
        x = t.column_stack([x, step()])
    base = step()

    def masked(rows):
        def hook(module, args):
            y = args[0].clone()
            y[rows, -1, 64:96] = 0
            return (y,)

        handle = m.gpt_neox.layers[1].attention.dense.register_forward_pre_hook(hook)
        try:
            return step()
        finally:
            handle.remove()

    always = masked(t.ones_like(take))
    live = masked(take)
    assert t.equal(live, t.where(take, always, base))
    return t.column_stack([x[:, -2:], base, always, live])


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    source = runpy.run_path("../207/run.py")
    models = json.loads(Path("models.json").read_text())
    nets = [
        GPTNeoXForCausalLM.from_pretrained(
            f"/tmp/{i}", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for i in [14, 70]
    ]
    fingerprint = source["source"]["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"][::2]
    assert list(map(fingerprint, nets)) == expected
    small, big = [PromptHead(m.gpt_neox, source["alphabet"]()).eval() for m in nets]
    rows = source["train"]("paired")
    assert rows.shape == (1280, 39)
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((expected, t.__version__)).encode()
    )
    for name in [
        __file__,
        "models.json",
        "run.py",
        "slice_head.py",
        "descriptor.py",
        "../206/summary.json",
        "../207/run.py",
    ]:
        key.update(Path(name).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    cache.mkdir(exist_ok=True)
    out = []
    for i, r in enumerate(rows.split(48)):
        f = cache / f"{i}.npy"
        if not f.exists():
            x = r[:, :36].clone()
            original = features(big, x, -1)
            ref = prob(original, models[0])
            take = ref >= models[0]["threshold"]
            probs = [ref, prob(features(small, x, -1), source["policies"][0])]
            errors = []
            flips = []
            for model in models[1:]:
                seed = model["seed"]
                probs.append(prob(features(big, x, seed), model))
                joint = features(big, x, seed, True)
                errors.append(abs(original - joint).max(1))
                flips.append((prob(joint, models[0]) >= models[0]["threshold"]) != take)
            pred = rollout(nets[0], x, t.from_numpy(take))
            data = np.column_stack([r[:, 36:], pred, *probs, *errors, *flips])
            np.save(cache / "tmp.npy", data)
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert list(map(fingerprint, nets)) == expected
    np.savetxt("paired.csv", np.vstack(out), delimiter=",", fmt="%.17g")
    Path("environment.json").write_text(
        json.dumps(
            dict(
                cache=str(cache),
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
