from evaluate import np, choose
import unittest


class Test(unittest.TestCase):
    def test_ignore_token_gate(self):
        x = np.zeros((2, 5, 10))
        x[:, 0] = 1
        x[:, 1, 9] = 10
        x[1, 1, 5] = 3
        self.assertEqual(choose(x).tolist(), [2, 5])
