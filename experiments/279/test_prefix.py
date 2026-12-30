from generate import *
import unittest


class Test(unittest.TestCase):
    def test_pair(self):
        y = make()
        self.assertEqual(y.shape, (192, 30))
        np.testing.assert_equal(match(y[:, 1:27]).argmax(1), np.tile([0, 1], 96))
        np.testing.assert_equal(y[::2, 25:], y[1::2, 25:])
