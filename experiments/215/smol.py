from run import np, t, Path, time, json, resource, runpy
from dates import tables
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(2)
    path = "/tmp/SmolLM2-135M"
    tok = Tokenizer.from_file(path + "/tokenizer.json")

    def ids(x):
        return tok.encode(x, add_special_tokens=False).ids

    pairs = [
        p
        for g in tables(json.loads(Path("config.yaml").read_text()))["event_train"][:32]
        for p in g
    ]
    assert all(ids(q + y) == ids(q) + ids(y) and len(ids(y)) == 6 for q, y in pairs)
    x = t.tensor([ids(q) for q, y in pairs])
    m = (
        LlamaForCausalLM.from_pretrained(
            path, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    sha = fp(m)
    out = []
    for b in x.split(16):
        cache = None
        pred = []
        for _ in range(6):
            z = m.model(b, past_key_values=cache, use_cache=True)
            cache = z.past_key_values
            b = m.lm_head(z.last_hidden_state[:, -1]).argmax(1, keepdim=True)
            pred.append(b)
        out.append(t.cat(pred, 1))
    assert fp(m) == sha
    np.savetxt(
        "smol.csv",
        t.cat([t.tensor([ids(y) for q, y in pairs]), t.cat(out)], 1).numpy(),
        delimiter=",",
        fmt="%d",
    )
    Path("smol.json").write_text(
        json.dumps(
            dict(
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                frozen=sha,
                updated=0,
                params=sum(p.numel() for p in m.parameters()),
                length=x.shape[1],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
