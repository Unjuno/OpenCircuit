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


class Routing(unittest.TestCase):
    def test_no_test_labels(self):
        from evaluate import np, predict, choose

        y = np.zeros((3, 4))
        y[2] = 99
        p = predict(np.eye(3), y, [0, 1], [2])
        np.testing.assert_equal(p, np.zeros((1, 4)))
        np.testing.assert_equal(choose(np.array([[1, 1, 0, 1], [0, 0, 1, 0]])), [0, 2])
