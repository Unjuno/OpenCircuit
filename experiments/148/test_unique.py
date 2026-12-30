from prompts import group
import unittest


class Test(unittest.TestCase):
    def test_repeat(self):
        ids = list(range(100))
        ids[39:42] = ids[36:39]
        a = group(ids, 20, 99, unique=True)
        self.assertEqual(len({tuple(r[:10]) for r in a}), 5)
