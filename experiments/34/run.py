import sys, json, time, csv, resource, hashlib, importlib.util
from pathlib import Path
import torch as t
import numpy as np

sys.path.insert(0, "../33")
from inputs import generate

spec = importlib.util.spec_from_file_location("screen", "../33/run.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def intervene(m, x, heads):
    def mask(module, args):
        z = args[0].clone()
        for h in heads:
            z[:, -2:, h * 32 : (h + 1) * 32] = 0
        return (z,)

    handle = m.gpt_neox.layers[0].attention.dense.register_forward_pre_hook(mask)
    try:
        return m.embed_out(m.gpt_neox(x, use_cache=False).last_hidden_state[:, -2:])
    finally:
        handle.remove()


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    rows = t.tensor(generate(p.C["seed"], p.C["tables"])).reshape(-1, 19)
    model = (
        p.GPTNeoXForCausalLM.from_pretrained(
            "/tmp/14", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    sha = p.fingerprint(model)
    assert (
        sha == json.load(open("../11/environment.json"))["frozen_before_and_after"][0]
    )
    cache = (
        Path("/tmp")
        / hashlib.sha256(
            Path(__file__).read_bytes()
            + rows.numpy().tobytes()
            + str((p.C, sha, t.__version__)).encode()
        ).hexdigest()
    )
    cache.mkdir(exist_ok=True)
    records = []
    for k, heads in [("base", []), ("one", [1]), ("two", [2]), ("both", [1, 2])]:
        for j, r in enumerate(rows.split(p.C["batch"])):
            f = cache / f"{k}{j}.npz"
            if not f.exists():
                l = intervene(model, r[:, :18], heads)
                if not j and len(heads) == 1:
                    ref = p.forward(
                        model, r[:, :18], t.full((len(r),), heads[0]), False
                    )
                    t.testing.assert_close(l, ref)
                y = r[:, 17:]
                lp = l.log_softmax(-1).gather(2, y.unsqueeze(-1)).squeeze(-1).sum(1)
                hit = (l.argmax(-1) == y).all(1)
                np.savez(cache / "tmp.npz", hit=hit.numpy(), lp=lp.numpy())
                (cache / "tmp.npz").replace(f)
            with np.load(f) as d:
                for a, (hit, lp) in enumerate(zip(d["hit"], d["lp"])):
                    i = j * p.C["batch"] + a
                    records.append(
                        [
                            k,
                            i // 4,
                            ["number", "noun"][i // 2 % 2],
                            ["first", "last"][i % 2],
                            int(hit),
                            float(lp),
                        ]
                    )
        print(k, flush=True)
    assert sha == p.fingerprint(model)
    with open("audit.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["arm", "table", "kind", "query", "hit", "logp"])
        w.writerows(records)
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=sha,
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
