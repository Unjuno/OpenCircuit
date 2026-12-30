import unittest
from prompts import matched


class Test(unittest.TestCase):
    def test_offsets(self):
        rows = matched(list(range(1300)), 0, 1200)
        self.assertEqual([x[7] for x in rows], [1047, 1140, 1143, 1146, 1149])
        self.assertTrue(all(x[10:] == rows[0][10:] for x in rows))
