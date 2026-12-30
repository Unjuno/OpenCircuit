from experiment import actions, np
from generate import make, match
import unittest


class Test(unittest.TestCase):
    def test_masks(self):
        a = actions()
        np.testing.assert_equal(a[1:].sum((2, 3)), 54)
        np.testing.assert_equal(a[4], a[2:4].mean(0))
        np.testing.assert_equal((a[1] == 3).sum((1, 2)), 3)

    def test_slots(self):
        x = make()
        np.testing.assert_equal(x, make("70"))
        m = match(x[:, :32])
        np.testing.assert_equal(m.reshape(10, 40, 5).sum(1), 8)
        for r, j in zip(x, m.argmax(1)):
            np.testing.assert_equal(r[j * 6 + 2 : j * 6 + 5], r[32:])
