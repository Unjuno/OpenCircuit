import torch as t
import unittest
from ranking import candidates, rank


class Test(unittest.TestCase):
    def test_prompt(self):
        self.assertEqual(
            candidates(t.arange(20)[None]).tolist(),
            [[[2, 3, 4], [8, 9, 10], [14, 15, 16]]],
        )

    def test_joint(self):
        a = t.zeros(1, 3, 7, 3)
        a[0, 0, 0] = t.tensor([1, -1, -1])
        self.assertEqual(rank(a).tolist(), [[1, 0, 0, 0, 0, 0, 0]])
