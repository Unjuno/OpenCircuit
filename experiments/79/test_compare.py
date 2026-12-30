import numpy as np
import unittest
from evaluate import compare


class Test(unittest.TestCase):
    def test_compare(self):
        y = np.eye(4, dtype=bool)
        np.testing.assert_equal(
            compare(y.diagonal(), y[:, 0], np.zeros(4), np.arange(4), y), [0.75, 0.75]
        )
