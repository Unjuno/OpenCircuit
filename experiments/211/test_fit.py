from fit import counts, np, score
import unittest


class Events(unittest.TestCase):
    def test_tradeoff(self):
        h = np.array([[1, 0], [0, 1], [0, 1], [0, 1]])
        self.assertEqual(counts(h, True)[0], counts(h, False)[0])

    def test_ignores_branch(self):
        event = dict(w=[1, 2], b=0)
        model = {"A": dict(rescue=event, harm=dict(w=[0, 0], b=0))}
        f = np.ones((2, 18))
        f[1, 2:] = -7
        self.assertEqual(*score(f, model, "A"))
