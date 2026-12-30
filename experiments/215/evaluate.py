from run import np, json, Path, candidates, sys


def report():
    old = np.loadtxt("../211/event_train.csv", delimiter=",")
    p = np.loadtxt("months.csv", delimiter=",")
    c = candidates()
    base = c.index((1, 2, 0))
    assert p.shape == (1920, 73)
    np.testing.assert_array_equal(
        np.argwhere(p[:, [0, base]] != old[:, 5:7]), [[422, 1]]
    )
    assert old[422, 0] != old[422, 3]
    assert json.loads(Path("audit.json").read_text())["24_False"][0] == 740
    hit = (old[:, :2] == old[:, 3:5]).all(1)[:, None] & (p == old[:, 2, None])
    cross = np.arange(len(p)) % 4 != 0
    unique = hit & ~(hit[:, 0] | hit[:, base])[:, None]
    rank = sorted(
        range(1, len(c)),
        key=lambda i: (-int(hit[cross, i].sum()), -int(hit[~cross, i].sum()), c[i]),
    )
    rows = [
        "layer,head,scale,lookup,cross,unique_cross,lost_lookup_vs_intact,lost_cross_vs_mask"
    ]
    for i in [0] + rank:
        rows.append(
            ",".join(
                map(
                    str,
                    [
                        *c[i],
                        hit[~cross, i].sum(),
                        hit[cross, i].sum(),
                        unique[cross, i].sum(),
                        (hit[~cross, 0] & ~hit[~cross, i]).sum(),
                        (hit[cross, base] & ~hit[cross, i]).sum(),
                    ],
                )
            )
        )
    sm = np.loadtxt("smol.csv", delimiter=",")
    assert sm.shape == (128, 12)
    same = sm[:, :6] == sm[:, 6:]
    j = int(np.random.default_rng(21501).integers(24))
    summary = dict(
        selected=c[rank[0]],
        advance=bool(unique[cross, rank[0]].any()),
        random=[j // 4, j % 4, 0],
        smol_prefix=int(same[:, :4].all(1).sum()),
        smol_em=int(same.all(1).sum()),
        smol_cross=int(same.all(1).reshape(-1, 4)[:, 1:].sum()),
    )
    return "\n".join(rows) + "\n", json.dumps(summary, indent=2) + "\n"


if __name__ == "__main__":
    for name, value in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(value)
        else:
            assert Path(name).read_text() == value
