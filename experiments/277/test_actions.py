import unittest
from experiment import actions, np


class Test(unittest.TestCase):
    def test_mask(self):
        a = actions()
        np.testing.assert_allclose(a[1:].sum((2, 3)), 49)
        self.assertTrue(((a[1:4] != 1).sum((2, 3)) == 2).all())


class Split(unittest.TestCase):
    def test_slots(self):
        from generate import make, match

        x = make()
        np.testing.assert_equal(match(x[:, :26]).reshape(10, 32, 4).sum(1), 8)
