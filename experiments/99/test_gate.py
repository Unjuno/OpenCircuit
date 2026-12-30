import unittest
import numpy as np
from evaluate import choose


class Test(unittest.TestCase):
    def test_threshold(self):
        x = np.zeros((1, 1, 5, 9))
        x[0, 0, :, 0] = [2, 0, 1, -1, 1]
        x[0, 0, :, 1] = np.arange(5)
        x[..., 5:] = 7
        full, _, gate, drop = choose(x, 1)
        self.assertEqual(full[0, 0, 1, 0], 2)
        self.assertEqual(drop.tolist(), [[[False, True]]])
        self.assertEqual(gate[0, 0, 1, 0], 7)
