from experiment import actions, np
from generate import make, match
import unittest


class Test(unittest.TestCase):
    def test_schedule(self):
        a = actions()
        np.testing.assert_equal(a[1:4].sum((2, 3)), 54)
        np.testing.assert_equal(a[4].sum((1, 2)), 49)
        np.testing.assert_equal(a[4] > 1, a[1] > 1)

    def test_fresh(self):
        x = make()
        np.testing.assert_equal(match(x[:, :26]).reshape(10, 32, 4).sum(1), 8)

        def sig(a):
            return {
                tuple(sorted(map(tuple, r)))
                for r in a[:, :24].reshape(-1, 4, 6)[:, :, 2:5]
            }

        assert len(sig(x)) == 320
        for n in (268, 270, 271, 277, 278, 279):
            old = np.loadtxt(f"../{n}/tables.csv", delimiter=",", dtype=int)
            self.assertFalse(sig(x) & sig(old[:, -29:]))
