from data import pairs
import unittest


class Split(unittest.TestCase):
    def test_format(self):
        x = pairs("grad_train") + pairs("grad_val")
        self.assertEqual(len(set(q for q, y in x)), 320)
        self.assertEqual(len({q[:-13] for q, y in x}), 80)
        for i, (q, y) in enumerate(x):
            self.assertEqual(q.count("maps to"), 5)
            self.assertEqual(y in q, i % 4 == 0)
