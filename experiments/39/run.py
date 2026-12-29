import sys, json, time, csv, resource, hashlib, importlib.util
from pathlib import Path
import torch as t
import numpy as np

sys.path.insert(0, "../33")
from inputs import generate
from samples import fresh

spec = importlib.util.spec_from_file_location("screen", "../33/run.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def response(m, x):
    z = p.forward(m, x, t.full((len(x),), -1), False)
    return z, z - p.forward(m, x, t.full((len(x),), 13), False)


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    rows = t.tensor(
        np.concatenate([generate(37, 320)[:, 1], fresh(generate, p.C["seeds"])])
    ).reshape(-1, 19)
    a, b = [
        p.GPTNeoXForCausalLM.from_pretrained(
            "/tmp/" + i, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for i in ["14", "31"]
    ]
    hashes = list(map(p.fingerprint, [a, b]))
    assert (
        hashes == json.load(open("../11/environment.json"))["frozen_before_and_after"]
    )
    cache = (
        Path("/tmp")
        / hashlib.sha256(
            Path(__file__).read_bytes()
            + rows.numpy().tobytes()
            + str((hashes, t.__version__)).encode()
        ).hexdigest()
    )
    cache.mkdir(exist_ok=True)
    out = []
    feats = []
    for i, r in enumerate(rows.split(32)):
        f = cache / f"{i}.npz"
        if not f.exists():

            def predict(x):
                u, e = response(a, x)
                v = b.embed_out(
                    b.gpt_neox(x, use_cache=False).last_hidden_state[:, -2:]
                )
                ctrl = u - p.forward(a, x, t.full((len(x),), p.C["control"]), False)
                ls = [
                    u,
                    v,
                    (u + v) / 2,
                    0.25 * u + 0.75 * v,
                    v + 0.5 * e,
                    v + 0.5 * ctrl,
                ]
                top = [l[:, 0].log_softmax(1).topk(2).values for l in ls]
                return ls, t.cat(
                    [t.stack([z[:, 0], z[:, 0] - z[:, 1]], 1) for z in top], 1
                )

            ls, feat = predict(r[:, :18])
            if not i:
                changed = r[:, :18].clone()
                changed[:, 17] = 0
                assert t.equal(predict(changed)[1], feat)
            h = t.stack([(l.argmax(-1) == r[:, 17:]).all(1) for l in ls], 1)
            np.savez(cache / "tmp.npz", h=h.numpy(), feat=feat.numpy())
            (cache / "tmp.npz").replace(f)
        with np.load(f) as z:
            out.append(z["h"])
            feats.append(z["feat"])
        print(i, flush=True)
    assert hashes == list(map(p.fingerprint, [a, b]))
    np.savez("features.npz", x=np.concatenate(feats))
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        fmt="%d",
        delimiter=",",
        header="14m,31m,mean,weighted,transfer,control",
        comments="",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                cache=str(cache),
                frozen=hashes,
                peak_kib=resource.getrusage(0).ru_maxrss,
                torch=t.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
