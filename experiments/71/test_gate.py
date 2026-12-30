import numpy as np
import unittest
from policy import events, tune


class Test(unittest.TestCase):
    def test(self):
        h = np.eye(8, dtype=bool)[[0, 7]]
        q = np.zeros(2, dtype=int)
        np.testing.assert_array_equal(events(h, q), [[False, True], [True, False]])
        self.assertEqual(tune(np.array([0.01, 0.2]), h, q, [0, 0.01, 0.1, 1]), 0.1)
        self.assertEqual(tune(np.ones(2), np.ones_like(h), q, [0, 1]), 1)
