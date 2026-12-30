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

    def test_targeting(self):
        from evaluate import targeting, balanced

        g = np.array([[1, 0, 1, 0], [0, 0, 0, 1]], bool)
        d = np.array([[1, 0, 1, 0], [-1, 0, 0, 1]])
        np.testing.assert_allclose(targeting(g, d), [0.5, 2 / 9])
        np.testing.assert_allclose(balanced(np.array([1, 0, 0, 0])), [0.5])

    def test_calibration_isolation(self):
        from fit import train

        rng = np.random.default_rng(22301)
        x = rng.normal(size=(704, 19))
        a, b = rng.random((2, 704)) > 0.5
        first = train(x, a, b)
        x[512:] *= -3
        second = train(x, a, b)
        for k in first:
            for event in ("rescue", "harm"):
                self.assertEqual(first[k][event], second[k][event])
