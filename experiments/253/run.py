import time, resource, sys, runpy
from lists import np, json, Path, examples
import torch as t
from tokenizers import Tokenizer
from transformers import LlamaForCausalLM

sys.path.insert(1, "../212")


@t.no_grad()
def main():
    t.set_num_threads(3)
    start = time.monotonic()
    path = "/tmp/SmolLM2-135M-Instruct"
    m = (
        LlamaForCausalLM.from_pretrained(
            path, local_files_only=True, attn_implementation="eager"
        )
        .eval()
        .requires_grad_(False)
    )
    tok = Tokenizer.from_file(path + "/tokenizer.json")
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    sha = fp(m)
    assert sha == json.loads(Path("../27/environment.json").read_text())["frozen"][1]
    features = []
    for op in ("sort", "reverse"):
        x = t.tensor(
            [tok.encode(q, add_special_tokens=False).ids for q, _ in examples(op)]
        )
        for b in x.split(24):
            features.append(
                m.model(b, use_cache=False).last_hidden_state[:, -1].double().clone()
            )
    f = t.nn.functional.normalize(t.cat(features))
    np.savetxt("kernel.csv", (f @ f.T).numpy(), delimiter=",", fmt="%.10f")
    assert fp(m) == sha
    Path("environment.json").write_text(
        json.dumps(
            dict(
                frozen=sha,
                updated=0,
                seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
