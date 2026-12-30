from experiment import actions, np
import unittest


class Test(unittest.TestCase):
    def test_total(self):
        z = actions()
        np.testing.assert_equal(z.sum(1), 54)
        np.testing.assert_equal((z != 1).sum(1), [2, 3, 3])
        np.testing.assert_equal(z[0, 24:], 1)
