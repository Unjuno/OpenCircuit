from data import pairs
import unittest


class Test(unittest.TestCase):
    def test_disjoint(self):
        q = [q for k in ["grad_train", "grad_val", "transfer"] for q, _ in pairs(k)]
        self.assertEqual(len(set(s[:-13] for s in q)), 208)
        self.assertEqual(len(set(q)), 832)
