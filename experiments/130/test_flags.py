import unittest
from evaluate import flags, np


class Test(unittest.TestCase):
    def test_reflection(self):
        x = np.array([[[0, 1, 0, 1, -1], [0, 2, 0, 0, 3]]])
        self.assertEqual(flags(x).tolist(), [[0, 0, 0, 1, 1]])
