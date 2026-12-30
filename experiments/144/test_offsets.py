import unittest
from run import offsets


class Test(unittest.TestCase):
    def test_disjoint(self):
        a = sum([offsets(12000, p) for p in (137, 139, 141)], [])
        self.assertEqual(len(set(a)), 72)
