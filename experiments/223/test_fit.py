import unittest
from fit import features, calibrate, utility, np


class Tests(unittest.TestCase):
    def test_no_labels_or_branches(self):
        x = np.zeros((4, 32))
        d = np.ones((4, 2))
        f = features(x, d)
        x[:, :14] = 99
        d[:, 0] = 0
        np.testing.assert_array_equal(f, features(x, d))

    def test_abstain(self):
        a = np.ones(4, bool)
        self.assertEqual(calibrate(np.ones(4), a, ~a), 2.0)
        self.assertEqual(utility(a), 6)
        self.assertEqual(utility(np.array([True, False, False, False])), 3)
