import unittest
import numpy as np
from evaluate import contrasts


class Test(unittest.TestCase):
    def test_direction(self):
        y = np.zeros((2, 2, 2, 3, 6), bool)
        y[:, 0, :, 1, 3] = True
        y[:, 1, :, 2, 3] = True
        effects, rule = contrasts(y)
        for d in effects.values():
            np.testing.assert_array_equal(d, [1, 1])
        self.assertEqual(rule.sum(), 8)
