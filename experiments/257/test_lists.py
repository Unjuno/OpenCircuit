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
