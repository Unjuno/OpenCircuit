from fit import load, np, json


def fine(x):
    ts = np.geomspace(0.25, 4, 257)
    a = x[None] / ts[:, None, None, None]
    return ts[(np.logaddexp.reduce(a, axis=2) - a[:, :, 0]).mean(1).argmin(0)].tolist()


if __name__ == "__main__":
    with open("fine.json", "x") as f:
        json.dump(fine(load("../136/dev.csv")), f)
