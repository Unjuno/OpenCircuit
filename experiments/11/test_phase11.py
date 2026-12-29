import unittest
import numpy as np
from evaluate import choose, events, interval, hit


class TestPolicy(unittest.TestCase):
    def test_events(self):
        ok = np.array([[0, 0, 1, 1, 0, 1], [0, 0, 0, 0, 1, 1]], bool)
        np.testing.assert_array_equal(
            events(ok), [[[0, 0], [0, 1], [0, 0]], [[0, 0], [1, 0], [1, 0]]]
        )
        scores = np.array(
            [[[0, 0], [0.4, 0.5], [0, 0]], [[0, 0], [0.2, 0.1], [0.4, 0.1]]]
        )
        np.testing.assert_array_equal(choose(scores, 0), [2, 5])
        np.testing.assert_array_equal(hit(ok, choose(scores, 1)), [1, 0])

    def test_paired(self):
        self.assertEqual(interval(np.zeros(1024)), [0.0, 0.0])
