from data import pairs, Path, json, tables
import unittest


class Split(unittest.TestCase):
    def test_split(self):
        cfg = json.loads(Path("config.yaml").read_text())
        old = json.loads(Path("../220/config.yaml").read_text())
        self.assertEqual(list(cfg["counts"].items())[:-3], list(old["counts"].items()))
        keys = [g[0][0][:-8] for groups in tables(cfg).values() for g in groups]
        self.assertEqual(len(keys), len(set(keys)))
        for k in ["risk_train", "risk_cal", "risk_val"]:
            for i, (q, y) in enumerate(pairs(k)):
                self.assertEqual(y in q, i % 4 == 0)
