import numpy as np
import unittest
from rotate import rotate


class Test(unittest.TestCase):
    def test_cycle(self):
        x = rotate(np.arange(23)[None, None])
        self.assertEqual(x.shape, (1, 1, 3, 3, 23))
        for k in range(3):
            for p in range(3):
                row = x[0, 0, k, p]
                np.testing.assert_equal(row[18:], np.arange(5) + 6 * k)
                np.testing.assert_equal(row[:18:6], 6 * ((np.arange(3) + k - p) % 3))
