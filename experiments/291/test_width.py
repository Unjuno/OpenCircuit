import unittest
from experiment import actions, np
from generate import make, match


class Test(unittest.TestCase):
    def test_heads(self):
        np.testing.assert_equal((actions() > 1).sum(1), 2)

    def test_tables(self):
        x = make()
        for n in ("14", "70"):
            np.testing.assert_equal(x, make(n))
        np.testing.assert_equal(match(x[:, :26]).reshape(10, 24, 4).sum(1), 6)
