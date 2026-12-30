import unittest
from experiment import actions, np


class Test(unittest.TestCase):
    def test_mask(self):
        a = actions()
        np.testing.assert_equal(a[1] + a[2], 2)
        self.assertTrue(((a[1:] != 1).sum((2, 3)) == 2).all())


class Split(unittest.TestCase):
    def test_slots(self):
        from generate import make, match

        x = make()
        np.testing.assert_equal(match(x[:, :26]).reshape(10, 16, 4).sum(1), 4)

    def test_cross_family_layouts(self):
        from tokenizers import Tokenizer
        from pathlib import Path

        layouts = set()
        for n in [268, 270, 271, 272, 273]:
            m = "31" if n < 272 else "SmolLM2-135M"
            tok = Tokenizer.from_file("/tmp/" + m + "/tokenizer.json")
            raw = np.loadtxt(
                Path("..") / str(n) / "tables.csv", dtype=int, delimiter=","
            )
            for row in raw:
                layout = tuple(
                    tok.decode(r[2:5].tolist()) for r in row[:24].reshape(4, 6)
                )
                self.assertNotIn(layout, layouts)
                layouts.add(layout)
