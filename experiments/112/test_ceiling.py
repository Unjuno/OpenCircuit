import unittest
import numpy as np
from evaluate import ceiling


class Test(unittest.TestCase):
    def test_recombination(self):
        h = np.array([[1, 0], [0, 1], [1, 0], [1, 1], [0, 0], [1, 1]])
        np.testing.assert_equal(ceiling(h), [1, 0])
