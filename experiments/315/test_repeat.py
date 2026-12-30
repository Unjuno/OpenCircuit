from run import repeat
import unittest


class Test(unittest.TestCase):
    def test_format(self):
        self.assertTrue(repeat("hit, hit"))
        for x in ["foo", "a, b", "a, a, a", ", "]:
            self.assertFalse(repeat(x))
