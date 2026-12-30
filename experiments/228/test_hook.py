from run import hook_at, t
import unittest


class Test(unittest.TestCase):
    def test_first_head(self):
        x = t.ones(2, 1, 576)
        y = hook_at(2)(None, (x,))[0]
        self.assertEqual(y.sum(), 1280)
        self.assertTrue((y[:, :, :64] == 2).all())
        self.assertTrue((x == 1).all())

    def test_new(self):
        from run import tables, json, Path

        cfg = json.loads(Path("config.yaml").read_text())
        prior = json.loads(Path("../227/config.yaml").read_text())
        self.assertEqual(
            list(cfg["counts"].items())[:-1], list(prior["counts"].items())
        )
        keys = [g[0][0][:-8] for groups in tables(cfg).values() for g in groups]
        self.assertEqual(len(keys), len(set(keys)))

    def test_formats(self):
        from run import render

        for k in range(4):
            q, y = render("01-16 => 16/01\n01-16 =>", " 16/01", k)
            self.assertEqual(q.count("maps to"), 2 * (k >> 1))
            self.assertIn(y, q)
            self.assertEqual(y.count("."), k & 1)
