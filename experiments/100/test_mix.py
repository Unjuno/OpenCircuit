import unittest
import numpy as np
from evaluate import differences


class Test(unittest.TestCase):
    def test_mix(self):
        a = np.zeros((1, 1, 2, 9))
        a[:, :, 0, 0] = 1
        a[:, :, 0, 5:8] = 2
        a[:, :, 1, 5:8] = -3
        np.testing.assert_equal(differences(a, 0), [[[2, 0], [0, 3]]])
