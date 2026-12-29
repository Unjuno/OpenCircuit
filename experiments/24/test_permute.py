import numpy as np
import unittest
from run import paired


class Permute(unittest.TestCase):
    def test_swap(self):
        h = np.zeros((1, 2, 8, 2), int)
        h[0, 0, :, 0] = 1
        h[0, 1, :, 1] = 1
        h[0, 0, 0, 0] = 0
        a = np.repeat(np.arange(2)[:, None], 8, axis=1)
        np.testing.assert_array_equal(paired(h, np.stack([a, a[::-1]])), [7, 0])
