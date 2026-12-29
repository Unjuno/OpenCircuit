import unittest
import numpy as np
from evaluate import excess


class Test(unittest.TestCase):
    def test(self):
        idx = np.array([[0, 1], [1, 1]])
        gain = np.array([1, 0, -1, 0])
        selected = np.array([True, False, False, False])
        np.testing.assert_allclose(excess(gain, selected, idx), [1, 0])
        np.testing.assert_allclose(excess(gain, ~selected, idx), [-1, 0])
