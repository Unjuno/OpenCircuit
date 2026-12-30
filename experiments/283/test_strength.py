from experiment import actions, np
import unittest


class Test(unittest.TestCase):
    def test_schedule(self):
        a = actions()
        np.testing.assert_equal(a[1:4].sum((2, 3)), 54)

        np.testing.assert_equal(a[0], 1)
        self.assertEqual(a.shape, (4, 2, 6, 8))
        self.assertEqual(len(np.unique(a, axis=0)), 4)
