from run import rank, np
import unittest


class Test(unittest.TestCase):
    def test_max(self):
        self.assertEqual(rank(np.array([[[3, 4], [2, 1], [1, 5]]])).tolist(), [[1, -1]])
