from run import compare, np
import unittest


class Test(unittest.TestCase):
    def test(self):
        h = np.zeros((2, 3, 6), bool)
        h[:, 0, 4] = True
        h[0, 1, 4] = True
        h[:, 2, 3::2] = True
        np.testing.assert_equal(
            compare(h), [[1, 1, 1, 0, 1, 1], [1, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]]
        )
