import unittest
import numpy as np
from evaluate import forecast


class Test(unittest.TestCase):
    def test(self):
        np.testing.assert_array_equal(
            forecast(np.arange(-2, 3), {"coefficients": [-1, 2]}), [3, 1, 0, 1, 3]
        )
