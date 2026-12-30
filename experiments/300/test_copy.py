from run import copy_four
import unittest


class Test(unittest.TestCase):
    def test(self):
        self.assertEqual(copy_four([1, 2, 3, 4, 5, 6, 1, 2]), (3, 4, 5, 6))
        self.assertIsNone(copy_four([1, 2, 3, 1, 2, 4, 1, 2]))
        self.assertIsNone(copy_four([1, 2, 3, 4, 3, 4]))
        self.assertIsNone(copy_four([1, 2, 3, 4, 5, 6]))
