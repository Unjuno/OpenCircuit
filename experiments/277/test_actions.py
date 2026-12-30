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

    def test_no_reused_values(self):
        a = np.vstack(
            [
                np.loadtxt(f"../{n}/tables.csv", delimiter=",", dtype=int)
                for n in (268, 270, 271)
            ]
        )

        def values(x):
            return set(
                map(tuple, x[:, :24].reshape(-1, 4, 6)[:, :, 2:5].reshape(-1, 12))
            )

        from generate import make

        self.assertFalse(values(a) & values(make()))
