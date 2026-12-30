import unittest
from lists import groups, triples, examples


class Test(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(len(set(groups())), 90)
        self.assertEqual(len({tuple(x) for x in triples()}), 90)
        for k in ["sort", "reverse"]:
            rows = list(examples(k))
            self.assertEqual(sum(str(a) == y for a, (q, y) in zip(triples(), rows)), 30)
            for a, (q, y) in zip(triples(), rows):
                self.assertIn(str(a), q.splitlines()[-1])
                self.assertEqual(y, str(sorted(a) if k == "sort" else a[::-1]))


class Projection(unittest.TestCase):
    def test_orientation(self):
        from run import t, project
        from types import SimpleNamespace

        def make(v):
            m = SimpleNamespace(weight=t.full((128, 128), v))
            return SimpleNamespace(q_proj=m, o_proj=m)

        q, o, g = project(
            make(1), make(2), t.tensor([True, False]), t.tensor([1.25, 1.0])
        )
        self.assertEqual((q[1, 70].item(), o[1, 70].item(), g[70].item()), (2, 1, 1.0))


class Split(unittest.TestCase):
    def test_partition(self):
        self.assertEqual({tuple(sorted(r)) for r in triples()}, set(groups()[60:90]))


class Exact(unittest.TestCase):
    def test_null(self):
        from evaluate import exact

        self.assertEqual(exact([0] * 30), 1)
        self.assertEqual(exact([1] * 5 + [0] * 25), 1 / 32)
        self.assertEqual(exact([1, -1]), 0.75)
