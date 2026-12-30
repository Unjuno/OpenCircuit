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
