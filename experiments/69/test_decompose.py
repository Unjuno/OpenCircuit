import unittest
from evaluate import decompose


class Test(unittest.TestCase):
    def test(self):
        direction, even = decompose(-2, -1.75, -2.75)
        self.assertEqual((direction, even), (0.5, 0.25))
