from addition import np, Path, json


def lock():
    g = np.loadtxt("../230/gradient.csv", delimiter=",")[0]
    ids = np.argsort(-abs(g), kind="stable")[:8]
    local = np.ones(270)
    local[ids] -= 0.25 * np.sign(g[ids])
    source = json.loads(Path("../235/lock.json").read_text())
    return [source[0], source[1], local.tolist(), source[4]]


if __name__ == "__main__":
    Path("lock.json").write_text(json.dumps(lock()))
