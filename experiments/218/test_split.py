import sys

sys.path.insert(1, "../212")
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

    def test_balance(self):
        import numpy as np
        from evaluate import balanced

        self.assertEqual(balanced(np.array([True, False, False, False]))[0], 0.5)
        self.assertEqual(balanced(np.array([False, True, True, True]))[0], 0.5)
