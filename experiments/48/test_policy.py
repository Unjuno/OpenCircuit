import unittest
import numpy as np
from policy import events, decide


class Test(unittest.TestCase):
    def test(self):
        h = np.eye(5, dtype=bool)
        e = events(h)
        self.assertTrue(e[0, :, 1].all())
        self.assertTrue(e[4, 2, 0])
        np.testing.assert_array_equal(decide(e.astype(float), 0), [0, 1, 2, 0, 4])
        np.testing.assert_array_equal(decide(e.astype(float), 1), np.zeros(5))
