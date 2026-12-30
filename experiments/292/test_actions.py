import unittest
from experiment import actions, np


class Test(unittest.TestCase):
    def test_sets(self):
        z = actions()
        np.testing.assert_equal(z.max(1), [1.5, 3, 3])
        np.testing.assert_equal((z > 1).sum(1), [2, 3, 3])
