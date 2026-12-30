from book import *
import unittest


class Test(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len({a for a, b, c in verbs}), len(verbs))
        self.assertEqual(len(panel()), 40)
        self.assertTrue(
            all("\n" + a + "," not in cfg["prefix"] for a, b, c in verbs if len(a) > 2)
        )

    def test_line(self):
        self.assertEqual(parse(" ate, eaten\nabc"), "ate, eaten")


class Reverse(unittest.TestCase):
    def test_reversal(self):
        old = json.loads(Path("../314/config.yaml").read_text())["prefix"]
        for x, y in zip(old.splitlines(), cfg["prefix"].splitlines(), strict=True):
            a, b, c = x.split(", ")
            self.assertEqual(y, ", ".join([a, c, b]))
        self.assertEqual(
            Path("verbs.txt").read_bytes(), Path("../314/verbs.txt").read_bytes()
        )
