import unittest
import numpy as np
from evaluate import select


class Test(unittest.TestCase):
    def test_ties(self):
        x = np.zeros((8, 7, 5, 9))
        x[..., 1] = np.arange(5)
        x[:, :, 2:4, 0] = 1
        y = select(x)
        self.assertTrue((y[..., 1] == [0, 1, 2]).all())
