from run import np, auc_tables
from sklearn.metrics import roc_auc_score
import unittest


class Auc(unittest.TestCase):
    def test_duplicate_tables_and_ties(self):
        s = np.array([[1, 1], [3, 2], [0, 1]])
        y = np.array([[1, 0], [1, 0], [0, 1]], bool)
        draws = np.array([[0, 1, 1], [1, 2, 0], [0, 0, 0]])
        a, b = auc_tables(s, y, draws)
        self.assertAlmostEqual(a, roc_auc_score(y.flatten(), s.flatten()))
        np.testing.assert_allclose(
            b, [roc_auc_score(y[d].flatten(), s[d].flatten()) for d in draws]
        )
