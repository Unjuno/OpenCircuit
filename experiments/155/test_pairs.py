from evaluate import paired, np
import unittest


class Test(unittest.TestCase):
    def test_sign(self):
        x = np.zeros((1, 2, 12))
        x[0, :, 10] = [3, 5]
        x[0, :, 11] = [2, 3]
        self.assertEqual(paired(x)["interaction"].item(), 1)
