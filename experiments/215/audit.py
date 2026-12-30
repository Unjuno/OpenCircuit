from run import t, np, runpy, scale, GPTNeoXForCausalLM, Path, json


@t.no_grad()
def audit():
    t.set_num_threads(3)
    m = (
        GPTNeoXForCausalLM.from_pretrained(
            "/tmp/14", attn_implementation="eager", local_files_only=True
        )
        .eval()
        .requires_grad_(False)
    )
    rows = runpy.run_path("../207/run.py")["train"]("event_train")
    old = np.loadtxt("../211/event_train.csv", delimiter=",")
    x = t.column_stack([rows[:, :36], t.tensor(old[:, 3:5], dtype=t.long)])
    out = {}
    for n in [24, 64]:
        b = x[422 // n * n : 422 // n * n + n]
        for cached in [False, True]:
            kv = (
                m.gpt_neox(b[:, :-1], use_cache=True).past_key_values
                if cached
                else None
            )
            hook = m.gpt_neox.layers[1].attention.dense.register_forward_pre_hook(
                scale(2, 0)
            )
            try:
                z = m.gpt_neox(
                    b[:, -1:] if cached else b, past_key_values=kv, use_cache=cached
                )
                y = m.embed_out(z.last_hidden_state[:, -1])[422 % n]
                out[f"{n}_{cached}"] = [y.argmax().item(), (y[740] - y[805]).item()]
            finally:
                hook.remove()
    Path("audit.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    audit()
