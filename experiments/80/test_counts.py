import unittest
import numpy as np
from evaluate import counts


class Test(unittest.TestCase):
    def test_format(self):
        x = np.zeros((1, 2, 2, 12))
        x[..., 7] = 1
        x[..., 11] = [13, 187]
        x[0, 0, 0, 8] = 1
        w, e = counts(x)
        self.assertEqual((w.sum(), e.sum()), (3, 1))
