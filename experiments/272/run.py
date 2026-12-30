from tables268 import *
import torch as t, time, resource, sys, runpy
from transformers import LlamaForCausalLM
from tokenizers import Tokenizer

sys.path.insert(1, "../212")


def models():
    fp = runpy.run_path("../207/run.py")["source"]["p"]["fingerprint"]
    expected = json.loads(Path("../27/environment.json").read_text())["frozen"]
    nets = [
        LlamaForCausalLM.from_pretrained(
            "/tmp/SmolLM2-135M" + n, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
        for n in ("", "-Instruct")
    ]
    assert list(map(fp, nets)) == expected
    return nets, fp, expected


@t.no_grad()
def main():
    start = time.monotonic()
    t.set_num_threads(3)
    nets, fp, expected = models()
    a = data(Tokenizer.from_file("/tmp/SmolLM2-135M/tokenizer.json"))
    np.savetxt("tables.csv", a, delimiter=",", fmt="%d")
    x = a[:, :26]
    chunks = []
    for b in np.split(x, 4):
        weights = (match(b) * 4 - 1) / 3
        parts = []
        for net in nets:
            state = net.model(t.tensor(b), output_attentions=True, use_cache=False)
            values = t.cat([v[:, :, -1, 2:24:6] for v in state.attentions], 1).numpy()
            parts.append((values * weights[:, None, :]).sum(2))
        chunks.append(np.column_stack(parts))
    assert list(map(fp, nets)) == expected
    np.savetxt("descriptor.csv", np.vstack(chunks), delimiter=",", fmt="%.9g")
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
