from fit import lock, np
import unittest


class Test(unittest.TestCase):
    def test_null(self):
        a, b = lock()
        self.assertEqual(len(a), 13)
        np.testing.assert_allclose([sum(a), sum(b)], [1, 1])
        self.assertEqual(len(set(b[2:])), 1)
