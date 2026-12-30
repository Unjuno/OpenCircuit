from generate import make, np, match
import unittest


class Test(unittest.TestCase):
    def test_match(self):
        x = make()
        m = match(x[:, :26]).argmax(1)
        np.testing.assert_equal(m, np.tile(np.arange(4), 96))
        for row, i in zip(x, m):
            np.testing.assert_equal(row[6 * i + 2 : 6 * i + 5], row[26:])
        self.assertTrue((x[:, 24:].reshape(96, 4, 5) == x[::4, None, 24:]).all())
