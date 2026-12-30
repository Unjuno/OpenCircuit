from run import *
import unittest


class Test(unittest.TestCase):
    def test(self):
        y = np.array([[1, 0], [0, 1], [9, 9]])
        q = predict(np.eye(3), y, [0, 1], [2], 0.3)
        np.testing.assert_equal(q, [[0.5, 0.5]])
        self.assertFalse(decide(q)[0])
