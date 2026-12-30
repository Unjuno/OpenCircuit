import unittest, json
from pathlib import Path
from dates import tables


class Split(unittest.TestCase):
    def test_lookup(self):
        data = tables(json.loads(Path("config.yaml").read_text()))
        seen = set()
        for items in data.values():
            for group in items:
                self.assertEqual(len({q[:-8] for q, y in group}), 1)
                self.assertEqual(
                    [y in q for q, y in group], [True, False, False, False]
                )
                self.assertNotIn(group[0][0][:-8], seen)
                seen.add(group[0][0][:-8])
