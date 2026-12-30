import sys
import hashlib, json, resource, runpy, time
from pathlib import Path
import torch as t
import numpy as np
from tokenizers import Tokenizer
from transformers import GPTNeoXForCausalLM


sys.path.insert(0, "../82")
source = runpy.run_path("../82/run.py")
cfg = source["c"]
path = "/tmp/14"


split = sys.argv[1]
assert split in ["150", "165", "167"]
if split != "150":
    assert Path("choice.json").exists()
temps = cfg["temps"]
names = [
    f"{size}_{temp}_{i}"
    for size, ts in zip([14, 31, 70], temps)
    for temp in ts
    for i in range(3)
]


def data():
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    rows = []
    for i in json.loads(Path(f"../{split}/config.yaml").read_text())["test"]:
        if split == "150":
            folder, sha = json.loads(Path("../150/sources.json").read_text())[str(i)]
            f = Path(f"/tmp/books{folder}/{i}.txt")
            offset = 0.92
        elif split == "165":
            folder = (
                105
                if i in json.loads(Path("../134/config.yaml").read_text())["dev"]
                else 117
            )
            sha = json.loads(Path(f"../{folder}/sources.json").read_text())[str(i)]
            f = Path(f"/tmp/books{folder}/{i}.txt")
            offset = 0.85
        else:
            sha = json.loads(Path("../167/sources.json").read_text())[str(i)]
            f = Path(f"/tmp/{i}.txt")
            offset = 0.97
        assert hashlib.sha256(f.read_bytes()).hexdigest() == sha
        body = (
            f.read_text(encoding="utf-8-sig")
            .split("*** START OF", 1)[1]
            .split("\n", 1)[1]
            .split("*** END OF", 1)[0]
        )
        ids = tok.encode(body, add_special_tokens=False).ids
        for k in range(12):
            j = int((k + offset) * len(ids) / 12)
            rows.append(ids[j : j + 10])
    return t.tensor(rows)


def score(model, r):
    out = []
    for m, ts in zip(model, temps):
        for i in range(3):
            z = m.embed_out(
                m.gpt_neox(r[:, : 7 + i], use_cache=False).last_hidden_state[:, -1]
            ).double()
            out.append(
                t.stack(
                    [
                        -(z / temp)
                        .log_softmax(1)
                        .gather(1, r[:, 7 + i, None])
                        .squeeze(1)
                        for temp in ts
                    ],
                    1,
                )
            )
    return t.cat([t.stack(out[i : i + 3], 2).flatten(1) for i in [0, 3, 6]], 1).numpy()


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    rows = data()
    model = [
        (
            GPTNeoXForCausalLM.from_pretrained(
                folder, attn_implementation="eager", local_files_only=True
            )
            .eval()
            .requires_grad_(False)
        )
        for folder in (path, "/tmp/31", "/tmp/70")
    ]
    fingerprint = source["p"]["fingerprint"]
    expected = json.loads(Path("../70/environment.json").read_text())["frozen"]
    assert list(map(fingerprint, model)) == expected
    key = hashlib.sha256(
        rows.numpy().tobytes() + str((cfg, expected, t.__version__)).encode()
    )
    for file in (
        __file__,
        "config.yaml",
        "../154/choice.json",
        "../156/choice.json",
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
