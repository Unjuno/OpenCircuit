"""Replay the first validation batch with one month completion per query."""

from data import json, pairs, Path
from deploy import greedy
from fit import read, score
from run import np, t, LlamaForCausalLM, Tokenizer, runpy, time, resource


def main():
    start = time.monotonic()
    t.set_num_threads(3)
    path = "/tmp/SmolLM2-135M"
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    prompts = t.tensor(
        [tok.encode(q, add_special_tokens=False).ids for q, _ in pairs("risk_val")[:32]]
    )
    m = (
        LlamaForCausalLM.from_pretrained(
            path, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    sha = json.loads(Path("environment.json").read_text())["frozen"]
    assert fp(m) == sha
    policy = json.loads(Path("lock.json").read_text())["models"]["combined"]
    d = np.loadtxt("donor.csv", delimiter=",")[704:736, 1]
    pred, take = greedy(m, prompts, d, policy)
    assert fp(m) == sha
    f = read()[0][704:736]
    np.testing.assert_array_equal(take, score(f, policy) >= policy["threshold"])
    x = np.loadtxt("branches.csv", delimiter=",")[704:736]
    expected = np.where(take[:, None], x[:, 12:14], x[:, 10:12])
    np.testing.assert_array_equal(pred, np.column_stack([x[:, 6:10], expected]))
    Path("audit.json").write_text(
        json.dumps(
            dict(
                queries=len(take),
                taken=int(take.sum()),
                exact_token_matches=pred.size,
                frozen=sha,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
