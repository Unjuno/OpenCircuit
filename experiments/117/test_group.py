import unittest
from prompts import group


class Test(unittest.TestCase):
    def test_group(self):
        rows = group(list(range(200)), 20, 100)
        self.assertEqual([r[7] for r in rows], [27, 36, 39, 42, 45])
        self.assertTrue(all(r[10:] == rows[0][10:] for r in rows))
