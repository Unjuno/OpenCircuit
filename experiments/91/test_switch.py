import unittest
import torch as t
from ranking import prefer_full


class Test(unittest.TestCase):
    def test_tie(self):
        z = t.zeros(1, 3, 5, 3)
        z[:, 0, :, 0] = 2
        z[:, 1, 0, 1] = 5
        z[:, 1, 1, 1] = 3
        self.assertEqual(prefer_full(z).tolist(), [[True, False, False, False, False]])
