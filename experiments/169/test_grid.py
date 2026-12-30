from fit import json, Path
import unittest


class Test(unittest.TestCase):
    def test_grid(self):
        ts = json.loads(Path("config.yaml").read_text())["temps"]
        self.assertEqual(sum(map(len, ts)), 13)
        self.assertEqual([i for i, t in enumerate(sum(ts, [])) if t == 1], [2, 6, 10])
