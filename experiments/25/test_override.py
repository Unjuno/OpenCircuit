from evaluate import fallback, override
import unittest, numpy as np


class Rule(unittest.TestCase):
    def test_default(self):
        scores = np.zeros((8, 4))
        scores[0, 1] = 0.01
        np.testing.assert_array_equal(override(scores, 0.01), fallback(8))
        self.assertEqual(override(scores, 0)[0], 3)
