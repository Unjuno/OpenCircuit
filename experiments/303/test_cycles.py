import unittest
from cycles import *


class Test(unittest.TestCase):
    def test_cases(self):
        a = list(examples())
        self.assertEqual(len(set(r[-2] for r in a)), 114)
        self.assertEqual(sum(r[4] for r in a), 24)
        for _, _, _, s, _, q, y in a:
            self.assertEqual(rule(q, s), y)
            self.assertNotIn(y, q)

    def test_tokenizers(self):
        a, b, c, d, e = map(encode, cfg["models"])
        self.assertEqual(a, b)
        self.assertEqual(b, c)
        self.assertEqual(d, e)


class TestSelect(unittest.TestCase):
    def test_layers(self):
        from design import select

        d = select(np.random.default_rng(91).normal(size=270))
        self.assertEqual(len(set(d["random"])), 8)
        self.assertEqual(
            sorted(i // 9 for i in d["selected"]), sorted(i // 9 for i in d["random"])
        )
