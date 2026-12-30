import unittest
from experiment import actions, np


class Test(unittest.TestCase):
    def test_sets(self):
        z = actions()
        np.testing.assert_equal(z.max(1), [1.5, 3, 3])
        np.testing.assert_equal((z > 1).sum(1), [2, 3, 3])

    def test_cycle(self):
        from generate import panel as make

        x = make()
        for m in ["14", "70"]:
            np.testing.assert_equal(x, make(m))
        self.assertEqual(len(set(tuple(sorted(row[:10])) for row in x)), len(x))
        for i, row in enumerate(x):
            self.assertEqual(len(set(row[:10])), 10)
            np.testing.assert_equal(row[10:], row[i % 5 : i % 5 + 6])

    def test_split(self):
        from generate import panel

        old = np.loadtxt("../293/tables.csv", delimiter=",", dtype=int)
        assert not set(tuple(sorted(r[:10])) for r in old) & set(
            tuple(sorted(r[:10])) for r in panel()
        )
        other = np.loadtxt("../295/tables.csv", delimiter=",", dtype=int)
        self.assertEqual(len(panel()), 500)
        assert not set(tuple(sorted(r[:10])) for r in other) & set(
            tuple(sorted(r[:10])) for r in panel()
        )

    def test_vocabulary(self):
        from pathlib import Path
        import json

        words = lambda f: set(json.loads(Path(f).read_text())["words"].split())
        new = words("config.yaml")
        self.assertEqual(len(new), 32)
        self.assertFalse(new & words("../293/config.yaml"))
