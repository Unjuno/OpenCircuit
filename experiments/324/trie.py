from itertools import product
from string import ascii_uppercase
from pathlib import Path


def build(tok, restricted):
    words = (
        Path("codes.txt").read_text().split()
        if restricted
        else map("".join, product(ascii_uppercase, repeat=3))
    )
    trie = {}
    for word in words:
        ids = tok.encode(" " + word, add_special_tokens=False).ids
        assert tok.decode(ids) == " " + word
        for j, v in enumerate(ids):
            trie.setdefault(tuple(ids[:j]), set()).add(v)
    return {k: sorted(v) for k, v in trie.items()}
