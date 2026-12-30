from run import folds, ridge, np
import unittest


class Test(unittest.TestCase):
    def test_folds(self):
        seen = np.zeros(320)
        for train, test in folds():
            self.assertEqual(train.sum(), 192)
            self.assertEqual(test.sum(), 16)
            for axis in [0, 1]:
                self.assertFalse(
                    (
                        train.reshape(10, 32).any(axis) & test.reshape(10, 32).any(axis)
                    ).any()
                )
            seen += test
        np.testing.assert_array_equal(seen, 1)

    def test_constant(self):
        x = np.ones((5, 2))
        np.testing.assert_array_equal(ridge(x, np.zeros(5), x, 100), 0)
