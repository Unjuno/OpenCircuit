from lists import triples, examples
import unittest, ast


class Test(unittest.TestCase):
    def test_sample(self):
        rows = triples()
        self.assertEqual(len({tuple(sorted(r)) for r in rows}), 48)
        for op in ["sort", "reverse"]:
            for r, (q, y) in zip(rows, examples(op)):
                self.assertIn(str(r), q.splitlines()[-1])
                self.assertEqual(
                    ast.literal_eval(y),
                    sorted(r) if op == "sort" else list(reversed(r)),
                )

    def test_no_order_rule(self):
        from run import select

        self.assertEqual(select(["321", "123", "999"], [1, 2, 3])[0], 1)
        self.assertEqual(select(["123", "321", "999"], [1, 2, 3])[0], 1)
