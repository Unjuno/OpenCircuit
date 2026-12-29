import hashlib, json, resource, runpy, time
from pathlib import Path
import numpy as np
import torch as t

lib = runpy.run_path("../62/run.py")
c = lib["c"]
p = lib["p"]


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(4)
    rows = lib["lib"]["tables"]().reshape(2, 512, 18)[:, :256].reshape(512, 18)
    models = [
        p["GPTNeoXForCausalLM"]
        .from_pretrained(
            "/tmp/" + k, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for k in ("14", "31")
    ]
    hashes = json.loads(Path("../11/environment.json").read_text())[
        "frozen_before_and_after"
    ]
    assert list(map(p["fingerprint"], models)) == hashes
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((c, hashes, t.__version__)).encode()
    )
    for src in [__file__, "../62/run.py", "../58/run.py", "../33/run.py"]:
        key.update(Path(src).read_bytes())
    cache = Path("/tmp") / key.hexdigest()
    out = []
    for j, pair in enumerate(c["pairs"]):
        c["pair"] = pair
        folder = cache / str(j)
        folder.mkdir(parents=True, exist_ok=True)
        for i, r in enumerate(rows.split(c["batch"])):
            f = folder / f"{i}.npy"
            if not f.exists():
                values = lib["score"](*models, r, folder, i)
                np.save(folder / "tmp.npy", values)
                (folder / "tmp.npy").replace(f)
            a = np.load(f)
            assert np.array_equal(a[:, -1], np.load(folder / f"pred{i}.npy"))
            out.append(a[:, [9, 11, 14, 17, 21, 23, 24]])
            print(j, i, flush=True)
    assert list(map(p["fingerprint"], models)) == hashes
    np.savetxt(
        "audit.csv",
        np.concatenate(out),
        delimiter=",",
        header="anchor_hit,anchor_logp,first_logp,second_logp,joint_hit,joint_logp,prediction",
        comments="",
        fmt="%.17g",
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=hashes,
                seconds=time.monotonic() - start,
                cache=str(cache),
                peak_kib=resource.getrusage(0).ru_maxrss,
                torch=t.__version__,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
