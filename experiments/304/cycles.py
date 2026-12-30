import calendar, json
from pathlib import Path
import numpy as np

cfg = json.loads(Path("config.yaml").read_text())


def examples():
    for length in cfg["lengths"]:
        for sep in cfg["separators"]:
            for name, names in [
                ("days", list(calendar.day_name)),
                ("months", list(calendar.month_name)[1:]),
            ]:
                for i in range(len(names)):
                    sequence = (names * 2)[i : i + length + 2]
                    prompt = " " + (sep + " ").join(sequence[:length]) + sep
                    target = " " + (sep + " ").join(sequence[length:])
                    yield (
                        name,
                        i,
                        length,
                        sep,
                        (i + length - 1) % len(names) >= len(names) - 2,
                        prompt,
                        target,
                    )


def rule(prompt, sep):
    last = prompt[: -len(sep)].strip().split(sep + " ")[-1]
    for names in [list(calendar.day_name), list(calendar.month_name)[1:]]:
        if last in names:
            j = names.index(last)
            return " " + (sep + " ").join((names * 2)[j + 1 : j + 3])
    raise ValueError(last)


def encode(model):
    from tokenizers import Tokenizer

    t = Tokenizer.from_file("/tmp/" + model + "/tokenizer.json")
    ids = lambda s: t.encode(s, add_special_tokens=False).ids
    rows = []
    for _, _, n, _, _, q, y in examples():
        assert (
            len(ids(q)) == 2 * n and len(ids(y)) == 3 and ids(q + y) == ids(q) + ids(y)
        )
        assert not set(ids(y)[::2]) & set(ids(q))
        rows.append(ids(q + y))
    return rows
