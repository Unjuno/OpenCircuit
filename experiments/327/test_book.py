from book import *
import unittest


class Test(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(len({a for a, b, c in data}), len(data))
        self.assertEqual(len(panel()), 26)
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


class Scores(unittest.TestCase):
    def test_sum(self):
        from score import plan, total

        nodes, edges = plan([[0, 1], [0, 2, 1]])
        self.assertEqual(nodes, [(), (0,), (0, 2)])
        np.testing.assert_equal(
            total([[1], [0, 2, 3], [0, 4]], edges), [[3, 1], [8, 4]]
        )


class Reserve(unittest.TestCase):
    def test_disjoint(self):
        ids = np.random.default_rng(322).permutation(np.arange(3, 65))
        self.assertEqual(panel(), [data[i] for i in ids[36:]])
        self.assertFalse(
            set(tuple(data[i]) for i in ids[:36]) & set(map(tuple, panel()))
        )
        for f in ["codes.txt", "config.yaml", "countries.tsv"]:
            self.assertEqual(Path(f).read_bytes(), (Path("../325") / f).read_bytes())
