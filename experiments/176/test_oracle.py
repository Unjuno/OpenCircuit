import unittest
from run import ceiling, rank, np


class Oracle(unittest.TestCase):
    def test_switch(self):
        a, b = ceiling(np.array([[[1, 0], [0, 1], [1, 1]]]))
        self.assertEqual((a.item(), b.item()), (0, 1))

    def test_undefined(self):
        self.assertEqual(rank(np.zeros(4), np.ones(4)), {"count": 0})
