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
