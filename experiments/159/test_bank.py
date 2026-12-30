import json, unittest
from pathlib import Path


class Test(unittest.TestCase):
    def test_layers(self):
        a, b = [
            json.loads(Path(p + "config.yaml").read_text()) for p in ["../158/", ""]
        ]
        self.assertEqual(b["bank"], [h // 4 * 4 + (h + 1) % 4 for h in a["bank"]])
        self.assertEqual(a["test"], b["test"])
