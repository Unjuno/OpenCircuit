from cycles import *
import unittest


class Test(unittest.TestCase):
    def test_tasks(self):
        a = list(examples())
        self.assertEqual(len(set(r[-1] for r in a)), 64)
        for _, _, _, q, y in a:
            self.assertEqual(rule(q), y)
            self.assertFalse(
                set(q[:-1].strip().split(", ")) & set(y.strip().split(", "))
            )

    def test_tokenizers(self):
        a, b, c, d, e = map(encode, cfg["models"])
        self.assertEqual(a, b)
        self.assertEqual(b, c)
        self.assertEqual(d, e)
