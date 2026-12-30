from run import *
import unittest


class Test(unittest.TestCase):
    def test_partition(self):
        a = np.eye(4, dtype=bool)
        self.assertEqual(audit(a[:, :2], a[:, 1:3], a[:, 3]), [2, 1, 1, 1, 3])
