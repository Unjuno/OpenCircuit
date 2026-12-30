from run import np, json, Path, candidates, sys


def report():
    old = np.loadtxt("../211/event_train.csv", delimiter=",")
    p = np.loadtxt("months.csv", delimiter=",")
    c = candidates()
    base = c.index((1, 2, 0))
    assert p.shape == (1920, 71)
    np.testing.assert_array_equal(
        np.argwhere(p[:, [0, base]] != old[:, 5:7]), [[422, 1]]
    )
    assert old[422, 0] != old[422, 3]
    assert json.loads(Path("../215/audit.json").read_text())["24_False"][0] == 740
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
    best = next(i for i in rank if i != base)
    random = [v for v in c[2:] if v[2] == 0][np.random.default_rng(21601).integers(23)]
    single = np.loadtxt("../215/months.csv", delimiter=",")
    np.testing.assert_array_equal(p[:, :2], single[:, [0, 20]])
    l, h, v = c[best]
    col = 1 + (l * 4 + h) * 3 + (-1, 0, 2).index(v)
    solo = (old[:, :2] == old[:, 3:5]).all(1) & (single[:, col] == old[:, 2])
    interaction = hit[:, best].astype(int) - hit[:, base] - solo + hit[:, 0]
    summary = dict(
        selected=c[best],
        advance=bool(
            unique[cross, best].any()
            and hit[cross, best].sum() > hit[cross, base].sum()
        ),
        random=random,
        cross_interaction_hits=int(interaction[cross].sum()),
        cross_missed_by_all_singles=int((unique[cross, best] & ~solo[cross]).sum()),
    )
    return "\n".join(rows) + "\n", json.dumps(summary, indent=2) + "\n"


if __name__ == "__main__":
    for name, value in zip(["results.csv", "summary.json"], report()):
        if "--save" in sys.argv:
            Path(name).write_text(value)
        else:
            assert Path(name).read_text() == value
