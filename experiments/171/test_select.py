import unittest
from evaluate import np, summarize


class Test(unittest.TestCase):
    def test_select(self):
        x = np.array([[1, 2, 2, 2, 1.5, 5], [3, 3, 3, 3, 2.9, 1]])
        self.assertEqual(summarize(x, [(1, 2), (2, 3)])[1], (2, 3))
