from tokenizers import Tokenizer
import numpy as np

paths = ["/tmp/SmolLM2-135M", "/tmp/SmolLM2-135M-Instruct"]


def data():
    a, b = [Tokenizer.from_file(p + "/tokenizer.json") for p in paths]
    assert a.get_vocab(False) == b.get_vocab(False)
    groups = [
        "a b c d e f g h i j k l m n o p",
        "large small long short tall high low deep soft hard warm cold fast slow old young",
        "bear lion tiger horse sheep mouse lake ocean river sky mountain city village wall door window",
    ]
    rng = np.random.default_rng(27)
    seen = set()
    texts = []
    for _ in range(192):
        triples = list(zip(*(rng.choice(g.split(), 3, replace=False) for g in groups)))
        signature = tuple(sorted(triples))
        assert signature not in seen
        seen.add(signature)
        for sep in [":", " ="]:
            for end in [",", "\n"]:
                prompt = "".join(f" {k}{sep} {v} {w}{end}" for k, v, w in triples)
                for k, v, w in triples[::2]:
                    texts.append(prompt + f" {k}{sep} {v} {w}")

    def encode(tok):
        return np.array(
            [x.ids for x in tok.encode_batch(texts, add_special_tokens=False)]
        )

    rows = encode(a)
    assert rows.shape == (1536, 19) and np.array_equal(rows, encode(b))
    assert np.array_equal(rows[::2, 17:], rows[::2, 2:4])
    assert np.array_equal(rows[1::2, 17:], rows[1::2, 12:14])
    return rows
