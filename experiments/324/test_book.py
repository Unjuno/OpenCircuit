from book import *
import unittest


class Test(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(len({a for a, b, c in data}), len(data))
        self.assertEqual(len(panel()), 36)
        self.assertFalse(set(map(tuple, panel())) & set(map(tuple, data[:3])))
        self.assertTrue(all(len(c) == 3 for a, b, c in data))

    def test_score(self):
        self.assertEqual(parse(" Brasília, brl\nxxx"), ("brasilia", "brl"))
        self.assertNotEqual(parse("Rome, EUR, foo"), parse("Rome, EUR"))


class Inventory(unittest.TestCase):
    def test_inventory(self):
        codes = Path("codes.txt").read_text().split()
        self.assertEqual(len(set(codes)), 162)
        self.assertTrue(all(len(k) == 3 and k.isupper() for k in codes))
        self.assertEqual(
            Path("countries.tsv").read_bytes(),
            Path("../322/countries.tsv").read_bytes(),
        )
