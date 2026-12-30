from evaluate import choose, np
import unittest


class Test(unittest.TestCase):
    def test_path_indices(self):
        x = np.zeros((2, 5, 14))
        x[:, 0] = 1
        x[0, 2, 11] = 3
        x[0, 0, 9] = 10
        self.assertEqual(choose(x, list(range(9, 14))).tolist(), [11, 2])
        self.assertEqual(choose(x, list(range(4, 9))).tolist(), [2, 2])
