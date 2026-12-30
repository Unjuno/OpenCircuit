import sys

sys.path.insert(0, "../212")
import json, unittest
from pathlib import Path
from dates import tables


class Split(unittest.TestCase):
    def test_tables(self):
        data = tables(json.loads(Path("config.yaml").read_text()))
        prompts = [g[0][0][:-8] for split in data.values() for g in split]
        self.assertEqual(len(prompts), len(set(prompts)))
        for g in data["pair_test"]:
            self.assertEqual([y in q for q, y in g], [True, False, False, False])
