import unittest
import numpy as np
from evaluate import pairs


class Test(unittest.TestCase):
    def test_missing(self):
        a = np.tile(np.tile([0, 2], 512)[:, None], (1, 17))
        a[:, 15] = 3
        a[1, 3] = -1
        y = pairs(a)
        self.assertEqual(y.shape, (128, 2, 2, 3, 6))
        self.assertEqual((~y).sum(), 2)
        self.assertFalse(y[0, 0, 0, 0, 5])
