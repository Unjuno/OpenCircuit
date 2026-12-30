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


from design import select


class Selection(unittest.TestCase):
    def test_layers(self):
        z = select(np.stack([np.arange(270), np.zeros(270)]), np.array([1, 2]))
        self.assertEqual(z["selected"], list(range(269, 261, -1)))
        self.assertEqual(len(set(z["random"])), 8)
        self.assertTrue(all(v // 9 == 29 for v in z["random"]))
