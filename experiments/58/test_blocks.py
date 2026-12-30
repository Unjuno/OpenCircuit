import numpy as np
from evaluate import indices, interval
import unittest


class Test(unittest.TestCase):
    def test(self):
        idx = indices(5801)
        self.assertTrue((idx[:, :16] < 16).all() and (idx[:, 16:] >= 16).all())
        self.assertEqual(interval(np.repeat([0.0, 1.0], 512), idx), [0.5, 0.5])
