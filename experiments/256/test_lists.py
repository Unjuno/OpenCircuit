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


class TestFeatures(unittest.TestCase):
    def test_descriptors(self):
        from run import features

        a = features([["[1, 2, 3]"] * 4 + ["[2, 1, 4]"]], [[1, 2, 3]])
        self.assertEqual(a[0, 0, 6:10].tolist(), [1, 1, 1, 0.8])
        self.assertEqual(a[0, 4, 6:10].tolist(), [0, 1, 0, 0.2])
