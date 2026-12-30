from run import audit, np
import unittest


class Audit(unittest.TestCase):
    def test(self):
        h = np.array(
            [[0, 0, 0, 0, 1], [1, 0, 0, 1, 0], [0, 0, 0, 0, 1], [0, 0, 0, 1, 0]], bool
        )
        np.testing.assert_equal(
            audit(h, [4, 0, 0, 2]),
            [[1, 1, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1], [1, 0, 0, 1]],
        )
