import unittest
import numpy as np
from evaluate import ceiling


class Test(unittest.TestCase):
    def test(self):
        h = np.eye(8, dtype=bool)[[0, 1, 7, 0, 7, 7]]
        np.testing.assert_array_equal(ceiling(h[:, :7]), [True, False, False])
        self.assertTrue(ceiling(h).all())
