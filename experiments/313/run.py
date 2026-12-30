from cycles import *
import sys, time, resource

sys.path.insert(0, "../272")
from run import models, t


@t.no_grad()
def main():
    t.set_num_threads(3)
    start = time.monotonic()
    (m, d), fp, expected = models()
    data = t.tensor(encode(cfg["models"][3], 4))
    archive = t.tensor(
        np.loadtxt("../311/generated.csv", delimiter=",", dtype=int)
    ).reshape(35, 7, 7)
    assert t.equal(archive[:, 0], data[:, 16:])
    x = t.cat([data[:, :16], archive[:, 1, :2]], 1)
    scores = d.lm_head(d.model(x, use_cache=False).last_hidden_state[:, -1]).float()
    answers = []
    for digit in [scores.argmax(1)]:
        seq = t.cat([x, digit[:, None]], 1)
        cache = None
        for _ in range(4):
            r = m.model(
                seq if cache is None else seq[:, -1:],
                past_key_values=cache,
                use_cache=True,
            )
            cache = r.past_key_values
            seq = t.cat(
                [seq, m.lm_head(r.last_hidden_state[:, -1]).argmax(1, keepdim=True)], 1
            )
        answers.append(seq[:, 16:])
    prior = t.tensor(np.loadtxt("../312/generated.csv", delimiter=",", dtype=int))
    assert t.equal(answers[0], prior[:, :7])
    for branch in [archive[:, 1], answers[0]]:
        prefix = t.cat([data[:, :16], branch[:, :6]], 1)
        state = d.model(prefix, use_cache=False).last_hidden_state[:, -1]
        answers.append(
            t.cat([branch[:, :6], d.lm_head(state).argmax(1, keepdim=True)], 1)
        )
    assert list(map(fp, [m, d])) == expected
    np.savetxt("generated.csv", t.cat(answers, 1).numpy(), fmt="%d", delimiter=",")

    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
