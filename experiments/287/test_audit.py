from run import compare, np
import unittest


class Test(unittest.TestCase):
    def test(self):
        y = np.ones((3, 3), int)
        p = np.zeros((3, 9, 3), int)
        p[:2, 5] = 1
        p[0, 3, :2] = 1
        p[0, 4, 2] = 1
        p[2, 4] = 1
        np.testing.assert_equal(
            compare(p, y)[:, 2:6], [[1, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 0]]
        )
