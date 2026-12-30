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


class Match(unittest.TestCase):
    def test_sources(self):
        for f in ["countries.tsv", "book.py", "config.yaml"]:
            self.assertEqual(Path(f).read_bytes(), (Path("../322") / f).read_bytes())
