from book import *
import sys, time, resource

sys.path.insert(0, "../272")
from run import models, t, Tokenizer


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    nets, fp, expected = models()
    tok = Tokenizer.from_file("/tmp/SmolLM2-135M/tokenizer.json")
    prompts = [
        tok.encode(prompt(a), add_special_tokens=False).ids for a, b, c in panel()
    ]
    out = np.zeros((len(prompts), 5, cfg["tokens"]), dtype=int)
    for length in sorted(set(map(len, prompts))):
        idx = [i for i, p in enumerate(prompts) if len(p) == length]
        x = t.tensor([prompts[i] for i in idx])
        caches = [m.model(x[:, :-1], use_cache=True).past_key_values for m in nets]
        for j in range(5):
            b = x[:, -1:]
            switched = t.zeros(len(idx), dtype=t.bool)
            for k in range(cfg["tokens"]):
                logits = []
                for i, m in enumerate(nets):
                    if j < 2 and i != j:
                        continue
                    state = m.model(b, past_key_values=caches[i], use_cache=True)
                    logits.append(m.lm_head(state.last_hidden_state[:, -1]))
                if j < 2:
                    scores = logits[0]
                elif j == 2:
                    scores = sum(z.double().softmax(1) for z in logits)
                else:
                    scores = t.where(switched[:, None], logits[4 - j], logits[j - 3])
                b = scores.argmax(1, keepdim=True)
                out[idx, j, k] = b[:, 0].numpy()
                switched |= t.tensor(
                    [
                        "," in tok.decode([v], skip_special_tokens=False)
                        for v in b[:, 0].tolist()
                    ]
                )
            for cache in caches:
                cache.crop(length - 1)
    assert list(map(fp, nets)) == expected
    np.savetxt("generated.csv", out.reshape(len(out), -1), fmt="%d", delimiter=",")
    table = [
        [list(row), tok.decode(list(row), skip_special_tokens=False)]
        for row in sorted(set(map(tuple, out.reshape(-1, cfg["tokens"]).tolist())))
    ]
    Path("decoded.json").write_text(json.dumps(table, indent=1))
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=expected,
                updated=0,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                prefix_positions=2 * sum(len(p) - 1 for p in prompts),
                decode_positions=8 * cfg["tokens"] * len(out),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
