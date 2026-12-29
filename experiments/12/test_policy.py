import unittest
import numpy as np
from evaluate import select, hits, bounds


class Policy(unittest.TestCase):
    def test_abstain_and_argmax(self):
        gain = np.array([[0, 0.5], [0.25, 0.25], [-1, -2]])
        q = select(gain, [0, 1], 0.25)
        np.testing.assert_array_equal(q, [1, 2, 2])
        np.testing.assert_array_equal(hits(np.eye(3), q), [0, 0, 1])

    def test_interval(self):
        self.assertEqual(bounds(np.ones(1024)), [1, 1])
