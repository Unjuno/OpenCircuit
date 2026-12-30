from book import *
from trie import build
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
    cache = m.model(
        x[:, :-1],
        attention_mask=mask[:, :-1],
        position_ids=(mask[:, :-1].cumsum(1) - 1).clamp_min(0),
        use_cache=True,
    ).past_key_values
    out = []
    steps = []
    for restrict in [False, True]:
        trie = build(tok, restrict)
        cache.crop(n - 1)
        b = x[:, -1:]
        am = mask
        paths = [() for _ in prompts]
        count = 0
        while any(p in trie for p in paths):
            r = m.model(
                b,
                attention_mask=am,
                position_ids=am.sum(1, keepdim=True) - 1,
                past_key_values=cache,
                use_cache=True,
            )
            scores = m.lm_head(r.last_hidden_state[:, -1])
            nxt = []
            for i, p in enumerate(paths):
                if p not in trie:
                    nxt.append(0)
                    continue
                choices = trie[p]
                v = choices[int(scores[i, choices].argmax())]
                paths[i] = p + (v,)
                nxt.append(v)
            b = t.tensor(nxt)[:, None]
            am = t.cat([am, t.ones_like(b)], 1)
            count += 1
        steps.append(count)
        out.append([[p, tok.decode(list(p)).strip()] for p in paths])
    assert list(map(fp, nets)) == expected
    Path("generated.json").write_text(json.dumps(out))
    Path("env324.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                prefix_positions=len(prompts) * (n - 1),
                steps=steps,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
