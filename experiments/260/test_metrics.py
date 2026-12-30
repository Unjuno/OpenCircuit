from run import np, metrics
import unittest


class Test(unittest.TestCase):
    def test(self):
        x = np.array([list("abc"), list("abc")])
        p = np.array([list("abc"), list("ddd")])
        self.assertEqual(metrics(x, p, x), [1, 1, 1, 1, 1])
