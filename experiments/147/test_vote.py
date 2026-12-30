from run import alternatives, np
import unittest


class Test(unittest.TestCase):
    def test_tie(self):
        x = np.zeros((1, 5, 8))
        x[0, 3, [1, 3, 4]] = 1
        x[0, 2, [5, 6, 7]] = 2
        a, b = alternatives(x)
        self.assertEqual((a.item(), b.item()), (2, 3))
