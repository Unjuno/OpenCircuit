from dates import tables
import json, unittest
from pathlib import Path


class Fresh(unittest.TestCase):
    def test_overlap(self):
        g = tables(json.loads(Path("config.yaml").read_text()))
        prior = {t[0][0][:-8] for k in g if k != "fresh" for t in g[k]}
        self.assertEqual(len(prior), 560)
        self.assertEqual(len(g["fresh"]), 240)
        for group in g["fresh"]:
            self.assertNotIn(group[0][0][:-8], prior)
            self.assertEqual([y in q for q, y in group], [True, False, False, False])
