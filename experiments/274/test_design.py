from design import *
import unittest


class Test(unittest.TestCase):
    def test_weights(self):
        a = actions()
        np.testing.assert_allclose(a[1:].sum((2, 3)), 49)
        np.testing.assert_allclose(
            a[3:].sum(3) - 8, np.repeat((a[1:2].sum(3) - 8), 20, axis=0)
        )
        self.assertTrue(((a[3:] > 1).sum((2, 3)) == 2).all())
