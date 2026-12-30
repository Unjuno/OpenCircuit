from lists import quads, examples
import unittest, ast


class Test(unittest.TestCase):
    def test_sample(self):
        rows = quads()
        self.assertEqual(len({tuple(sorted(r)) for r in rows}), 64)
        for op in ["sort", "reverse"]:
            for r, (q, y) in zip(rows, examples(op)):
                self.assertIn(str(r), q.splitlines()[-1])
                self.assertEqual(
                    ast.literal_eval(y),
                    sorted(r) if op == "sort" else list(reversed(r)),
                )

    def test_disjoint(self):
        from lists import reserved

        self.assertFalse(reserved() & {tuple(sorted(r)) for r in quads()})


class TestRouter(unittest.TestCase):
    def test_fallback(self):
        from evaluate import route, features, np

        f = features([["[1, 2, 3, 4]"] * 5], [[1, 2, 3, 4]])
        self.assertTrue(f[0, :, 7].all())
        rule, choice = route(f, np.zeros(30))
        self.assertEqual((rule[0], choice[0]), (4, 4))
