from lists import combine
import unittest


class Test(unittest.TestCase):
    def test_duplicates(self):
        self.assertEqual(combine([1, 2, 3, 4], [1, 3, 5, 2]), [1, 2, 3, 5, 4])
        self.assertEqual(combine(range(8), range(9, 17))[:4], [0, 9, 1, 10])
