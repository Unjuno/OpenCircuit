from book import *
from score import plan, total
import sys, time, resource

sys.path.insert(0, "../272")
from run import models, t, Tokenizer


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    tok = Tokenizer.from_file("/tmp/SmolLM2-135M/tokenizer.json")
    raw = np.loadtxt("generated.csv", delimiter=",", dtype=int).reshape(
        len(panel()), 5, 12
    )[:, 0]
    prompts = []
    for (a, _, _), r in zip(panel(), raw):
        k = next(
            (i + 1 for i, v in enumerate(r) if tok.decode([int(v)]) == ","), len(r)
        )
        prompts.append(
            tok.encode(prompt(a), add_special_tokens=False).ids + r[:k].tolist()
        )
    n = max(map(len, prompts))
    x = t.tensor([[0] * (n - len(r)) + r for r in prompts])
    mask = t.tensor([[0] * (n - len(r)) + [1] * len(r) for r in prompts])
    nets, fp, expected = models()
    m = nets[0]
    words = [
        tok.encode(" " + k + "\n", add_special_tokens=False).ids
        for k in Path("codes.txt").read_text().split()
    ]
    assert all(w[-1] == 198 for w in words)
    nodes, edges = plan(words)
    out = []
    for index, prompt_ids in enumerate(prompts):
        cache = None
        scores = []
        for depth in range(4):
            paths = [p for p in nodes if len(p) == depth]
            if depth == 0:
                b = t.tensor([prompt_ids])
            else:
                cache.batch_select_indices(
                    t.tensor([prev.index(p[:-1]) for p in paths])
                )
                b = t.tensor([[p[-1]] for p in paths])
            res = m.model(b, past_key_values=cache, use_cache=True)
            cache = res.past_key_values
            logits = m.lm_head(res.last_hidden_state[:, -1])
            scores.extend(logits.log_softmax(1).numpy())
            prev = paths
        a = total(scores, edges)
        if index == 0:
            for j in [0, 10, 100]:
                seq = t.tensor([prompt_ids + words[j][:-1]])
                h = m.model(seq, use_cache=False).last_hidden_state[0, -len(words[j]) :]
                gold = (
                    m.lm_head(h)
                    .log_softmax(1)[t.arange(len(words[j])), words[j]]
                    .sum()
                    .item()
                )
                np.testing.assert_allclose(gold, a[j, 0], atol=0.001)
        out.append(a)
        np.savetxt(
            "/tmp/oc327-partial.csv", np.stack(out).reshape(len(out), -1), delimiter=","
        )
    assert list(map(fp, nets)) == expected
    np.savetxt("scores.csv", np.stack(out).reshape(len(out), -1), delimiter=",")
    Path("env325.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                prefix_positions=sum(len(p) - 1 for p in prompts),
                nodes=len(nodes),
                check_positions=sum(
                    len(prompts[0]) + len(words[j]) - 1 for j in [0, 10, 100]
                ),
                check_readouts=sum(len(words[j]) for j in [0, 10, 100]),
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
