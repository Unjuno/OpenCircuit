import unittest
import torch as t
from ranking import greedy, rank


class Test(unittest.TestCase):
    def test_disagreement(self):
        x = t.zeros(1, 3, 5, 3)
        x[:, 0, :, 0] = 1
        x[:, 1, :, 2] = 2
        self.assertTrue((rank(x) == 1).all())
        self.assertTrue((x[:, :, :, 0].argmax(1) == 0).all())
        hits = t.zeros(1, 3, 5, dtype=t.bool)
        hits[0, 2, 1] = True
        self.assertEqual(greedy(hits).tolist(), [[-1, 2, -1, -1, -1]])
        hits[0, 1, 1] = True
        with self.assertRaises(AssertionError):
            greedy(hits)
