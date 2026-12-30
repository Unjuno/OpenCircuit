from run import values, np
import unittest


class Test(unittest.TestCase):
    def test_symmetry(self):
        a = values(np.array([[0.1, 0.2, 0.3, 0.4, 0.4, 0.3]]), np.ones(6) / 6)
        self.assertAlmostEqual(a[0, 0], a[0, 1])
        self.assertAlmostEqual(a[0, 2], 0.0)
