import unittest
from experiment import actions, np


class Test(unittest.TestCase):
    def test_masks(self):
        a = actions()
        np.testing.assert_equal(a[0], 1)
        self.assertEqual((a[1] > 1).sum(), 4)
        self.assertEqual((a[5, 0] == 3).sum(), 2)
        np.testing.assert_equal(a[5, 1], 1)
