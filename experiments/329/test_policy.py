from policy import donor
import unittest


class Test(unittest.TestCase):
    def test_order(self):
        self.assertEqual([donor(i, False) for i in range(5)], [0, 1, None, 0, 1])
        self.assertEqual([donor(i, True) for i in range(5)], [0, 1, None, 1, 0])
