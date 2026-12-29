import sys, json, time, csv, resource, hashlib, importlib.util
from pathlib import Path
import torch as t
import numpy as np

sys.path.insert(0, "../33")
from inputs import generate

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
    rows = t.tensor(generate(36, 160)).reshape(-1, 19)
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
    bank = t.cat([response(a, x)[1] for x in rows[:128, :18].split(32)])
    rng = np.random.default_rng(36)
    noise = rng.integers(128, size=128).repeat(4)
    heads = rng.choice([i for i in range(24) if i != 13], 128).repeat(4)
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
    for i, r in enumerate(rows[128:].split(32)):
        f = cache / f"{i}.npy"
        if not f.exists():
            sl = slice(i * 32, (i + 1) * 32)
            x = r[:, :18]
            u, e = response(a, x)
            v = b.embed_out(b.gpt_neox(x, use_cache=False).last_hidden_state[:, -2:])
            random = u - p.forward(a, x, t.tensor(heads[sl]), False)
            ls = [
                u,
                v,
                (u + v) / 2,
                0.25 * u + 0.75 * v,
                v + 0.5 * bank[noise[sl]],
                v + 0.5 * random,
                v + 0.5 * e,
            ]
            h = t.stack([(l.argmax(-1) == r[:, 17:]).all(1) for l in ls], 1)
            np.save(cache / "tmp.npy", h.numpy())
            (cache / "tmp.npy").replace(f)
        out.append(np.load(f))
        print(i, flush=True)
    assert hashes == list(map(p.fingerprint, [a, b]))
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        fmt="%d",
        delimiter=",",
        header="14m,31m,mean,weighted,unrelated,random,transfer",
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
