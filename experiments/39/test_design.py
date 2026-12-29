import unittest
import numpy as np
from samples import signatures
from evaluate import gate


class Design(unittest.TestCase):
    def test_unordered(self):
        rows = np.arange(38).reshape(1, 2, 19)
        copy = rows.copy()
        copy[:, :, 0:5], copy[:, :, 5:10] = rows[:, :, 5:10], rows[:, :, 0:5]
        self.assertEqual(signatures(rows), signatures(copy))
        copy[:, :, 2] += 1
        self.assertNotEqual(signatures(rows), signatures(copy))

    def test_control(self):
        p = np.eye(5)[[0, 4, 1, 2]]
        decision = gate.choose(p, 4, 0.1)
        d = np.where(decision == 4, 5, decision)
        np.testing.assert_array_equal(d, [0, 5, 1, 2])
        hits = np.eye(6, dtype=bool)[[0, 4, 1, 2]]
        np.testing.assert_array_equal(gate.paired(hits, d), [False, True])
