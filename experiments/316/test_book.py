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


class Ordering(unittest.TestCase):
    def test_rotation(self):
        x = json.loads(Path("../314/config.yaml").read_text())
        a = x.pop("prefix").splitlines()
        self.assertEqual(cfg["prefix"].splitlines(), [a[0], a[2], a[3], a[1]])
        self.assertEqual(x, {k: v for k, v in cfg.items() if k != "prefix"})
        self.assertEqual(
            Path("verbs.txt").read_bytes(), Path("../314/verbs.txt").read_bytes()
        )
