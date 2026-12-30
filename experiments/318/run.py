from contextlib import chdir
import sys, time, resource
from pathlib import Path

sys.path.insert(0, str(Path("../317").resolve()))
with chdir("../317"):
    from probe import *


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    settings = json.loads(Path("config.yaml").read_text())
    assert json.loads(Path("../317/summary.json").read_text())["passed"]
    lock = json.loads(Path("../317/lock.json").read_text())
    tok = Tokenizer.from_file("/tmp/SmolLM2-135M/tokenizer.json")
    rows = inputs(tok)
    raw = np.loadtxt("../314/generated.csv", delimiter=",", dtype=int).reshape(
        40, 5, 8
    )[:, 1]
    nets, fp, expected = models()
    m = nets[1]
    x, mask, cache = states(m, [r for r, k in rows])
    out = []
    for heads in [[], lock["selected"], lock["random"]]:
        cache.crop(mask.shape[1] - 1)
        g = t.ones(40, 270)
        g[:, heads] = settings["scale"]
        b = x
        am = mask
        seq = []
        for j in range(settings["tokens"] - min(k for _, k in rows)):
            b = step(m, b, am, cache, g.view(40, 30, 9) if j == 0 else None).argmax(
                1, keepdim=True
            )
            seq.append(b)
            am = t.cat([am, t.ones_like(b)], 1)
        tokens = t.cat(seq, 1).numpy()
        block = np.array(
            [np.r_[r[:k], p[: 8 - k]] for r, (_, k), p in zip(raw, rows, tokens)]
        )
        if not heads:
            np.testing.assert_equal(raw, block)
        out.append(block)
    assert list(map(fp, nets)) == expected
    data = np.stack(out, axis=1)
    np.savetxt("generated.csv", data.reshape(40, -1), fmt="%d", delimiter=",")
    Path("decoded.json").write_text(
        json.dumps(
            [
                [list(r), tok.decode(list(r), skip_special_tokens=False)]
                for r in sorted(set(map(tuple, data.reshape(-1, 8).tolist())))
            ],
            indent=1,
        )
    )
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                prefix=40 * (mask.shape[1] - 1),
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
