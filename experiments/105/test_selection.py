import unittest
import numpy as np
from selection import select


class Test(unittest.TestCase):
    def test_tie(self):
        self.assertIsNone(select(np.ones((3, 3)), [9, 49]))
        self.assertEqual(select(np.array([[0, 2, 2], [0, 1, 1]]), [9, 49]), 9)
