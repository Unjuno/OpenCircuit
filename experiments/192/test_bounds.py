import unittest
from run import bounds, np


class Bounds(unittest.TestCase):
    def test_three_actions(self):
        self.assertEqual(bounds(np.eye(3, dtype=bool)[None]), [0, 0, 0, 1])

    def test_two_actions(self):
        self.assertEqual(bounds(np.array([[[1, 0, 0], [0, 1, 1]]], bool)), [0, 1, 1, 1])
