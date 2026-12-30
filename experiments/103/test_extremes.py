from evaluate import extremes
import unittest
import numpy as np


class Test(unittest.TestCase):
    def test_tie(self):
        a = np.array([[[[1, 99], [2, 1], [2, 7], [0, 11]]]])
        np.testing.assert_equal(extremes(a), [[[[0, 11], [2, 1]]]])
