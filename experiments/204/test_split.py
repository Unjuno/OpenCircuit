from dates import tables
import json, unittest
from pathlib import Path


class Fresh(unittest.TestCase):
    def test_overlap(self):
        g = tables(json.loads(Path("config.yaml").read_text()))
        prior = {t[0][0][:-8] for k in g if k != "replication" for t in g[k]}
        self.assertEqual(len(prior), 920)
        self.assertEqual(len(g["replication"]), 320)
        for group in g["replication"]:
            self.assertNotIn(group[0][0][:-8], prior)
            self.assertEqual([y in q for q, y in group], [True, False, False, False])
