import unittest
import numpy as np
from evaluate import contrasts


class Test(unittest.TestCase):
    def test_factors(self):
        d = contrasts(np.array([[1, 0, 1, 0], [1, 1, 0, 0]]))
        np.testing.assert_array_equal(d["keys"], [-1, 0])
        np.testing.assert_array_equal(d["values"], [0, -1])
        np.testing.assert_array_equal(d["difference"], d["keys"] - d["values"])
        self.assertFalse(d["interaction"].any())
