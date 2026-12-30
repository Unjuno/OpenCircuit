from run import banks
import unittest


class Test(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(len(banks()), 250)
        self.assertEqual({sum(i in b for b in banks()) for i in range(4, 14)}, {125})
