import unittest
from experiment import actions, np


class Test(unittest.TestCase):
    def test_mask(self):
        a = actions()
        np.testing.assert_equal(a[1] + a[2], 2)
        self.assertTrue(((a[1:] != 1).sum((2, 3)) == 2).all())


class Split(unittest.TestCase):
    def test_slots(self):
        from generate import make, match

        x = make()
        np.testing.assert_equal(match(x[:, :26]).reshape(10, 32, 4).sum(1), 8)
