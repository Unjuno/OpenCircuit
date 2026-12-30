from fit import offsets, np, json, Path
import sys


def task(h):
    return np.column_stack([h[:, 0], h[:, 1:].mean(1)])


def report():
    for split in ["adapt", "confirm"]:
        env = json.loads(Path(split + "_environment.json").read_text())
        assert (
            env["updated"] == 0
            and env["frozen"]
            == json.loads(Path("../70/environment.json").read_text())["frozen"][:1]
        )
    delta = np.array(json.loads(Path("offsets.json").read_text()))
    np.testing.assert_allclose(delta, offsets(np.loadtxt("adapt.csv", skiprows=1)))
    z = np.loadtxt("confirm.csv", delimiter=",", skiprows=1).reshape(160, 4, 4, 9)
    assert np.isfinite(z).all()
    np.testing.assert_array_equal(z[:, :, :, 8], z[:, :, :, 7] >= np.log(9))
    draws = np.random.default_rng(20501).integers(160, size=(20000, 160))
    rows = ["format,policy,lookup,cross,balanced,taken"]
    passed = True
    out = {}
    for k, name in enumerate(["original", "arrow", "separators", "both"]):
        x = z[:, k]
        h = (x[:, :, :2] == x[:, :, 3:5]).all(2)[:, :, None] & (
            x[:, :, 2, None] == x[:, :, 5:7]
        )
        results = {}
        for policy, take in dict(
            intact=np.zeros((160, 4), bool),
            frozen=x[:, :, 8].astype(bool),
            adjusted=x[:, :, 7] - delta[k] >= np.log(9),
            parser=np.tile([False, True, True, True], (160, 1)),
        ).items():
            y = np.where(take, h[:, :, 1], h[:, :, 0])
            results[policy] = task(y)
            rows.append(
                ",".join(
                    map(
                        str,
                        [
                            name,
                            policy,
                            y[:, 0].sum(),
                            y[:, 1:].sum(),
                            task(y).mean(),
                            take.sum(),
                        ],
                    )
                )
            )
        if not k:
            continue
        for key in ["intact", "lookup"] + (["frozen"] if k in (1, 3) else []):
            diff = results["adjusted"] - results["intact" if key == "lookup" else key]
            d = diff[:, 0] if key == "lookup" else diff.mean(1)
            ci = np.quantile(d[draws].mean(1), [0.025 / 8, 1 - 0.025 / 8])
            out[name + "_vs_" + key] = [d.mean(), *ci]
            if ci[0] <= (-0.05 if key == "lookup" else 0):
                passed = False
    out["passes"] = passed
    return {
        "results.csv": "\n".join(rows) + "\n",
        "summary.json": json.dumps(out, indent=2) + "\n",
    }


if __name__ == "__main__":
    for f, s in report().items():
        if "--save" in sys.argv:
            Path(f).write_text(s)
        assert Path(f).read_text() == s
