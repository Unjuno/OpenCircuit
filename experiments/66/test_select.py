import unittest
import numpy as np
from run import select


class Test(unittest.TestCase):
    def test(self):
        p = np.array([[0, -3, 3, 3], [2, -1, 4, 0]])
        np.testing.assert_array_equal(select(p, 2), [[0, 1, 1, 0], [1, 0, 1, 0]])
