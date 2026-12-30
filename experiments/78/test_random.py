import unittest
import numpy as np
from evaluate import expectation


class Test(unittest.TestCase):
    def test_groups(self):
        out = np.eye(4)[:3]
        np.testing.assert_equal(
            expectation(np.array([0, 0, 1]), np.arange(3), out), [0.5, 0.5, 1]
        )
