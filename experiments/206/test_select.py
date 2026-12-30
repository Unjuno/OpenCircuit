import unittest
from run import np, winners


class Select(unittest.TestCase):
    def test_ranges(self):
        d = np.zeros(72)
        d[10] = d[54] = -1
        self.assertEqual(winners(d), [10, 54, 0, 24])
