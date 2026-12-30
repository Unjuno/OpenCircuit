from probe import *
from design import select
import resource, time


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    tok = Tokenizer.from_file("/tmp/SmolLM2-135M/tokenizer.json")
    rows = inputs(tok)
    raw = np.loadtxt("../314/generated.csv", delimiter=",", dtype=int).reshape(
        40, 5, 8
    )[:, 1]
    group = []
    targets = []
    for (_, b, c), r in zip(panel(), raw):
        s = parse(tok.decode(r.tolist(), skip_special_tokens=False))
        group.append((2 if b == c else 1) if s == f"{b}, {b}" else 0)
        targets.append(tok.encode(" " + c, add_special_tokens=False).ids[0])
    assert group.count(1) == 12 and group.count(2) == 19
    nets, fp, expected = models()
    m = nets[1]
    x, mask, cache = states(m, [r for r, k in rows])

    def loss(g):
        cache.crop(mask.shape[1] - 1)
        scores = step(m, x, mask, cache, g)
        np.testing.assert_equal(
            scores.detach().argmax(1).numpy(), [r[k] for r, (_, k) in zip(raw, rows)]
        ) if g.requires_grad else None
        return t.nn.functional.cross_entropy(
            scores.double(), t.tensor(targets), reduction="sum"
        )

    g = t.ones(40, 30, 9, requires_grad=True)
    grad = t.autograd.grad(loss(g), g)[0]
    with t.no_grad():
        v = grad / grad.norm() * 0.02
        check = [grad.norm().item(), ((loss(g + v) - loss(g - v)) / 0.04).item()]
    np.testing.assert_allclose(*check, rtol=0.03, atol=0.002)
    assert list(map(fp, nets)) == expected
    a = grad.numpy().reshape(40, -1)
    np.savetxt("gradient.csv", np.column_stack([group, a]), delimiter=",")
    Path("lock.json").write_text(json.dumps(select(a, np.array(group)), indent=2))
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                check=check,
                prefix=40 * (mask.shape[1] - 1),
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
