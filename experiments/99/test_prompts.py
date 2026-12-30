import unittest
from prompts import matched


class Test(unittest.TestCase):
    def test_offsets(self):
        rows = matched(list(range(900)), 0, 800)
        self.assertEqual([x[7] for x in rows], [557, 650, 653, 656, 659])
        self.assertTrue(all(x[10:] == rows[0][10:] for x in rows))
