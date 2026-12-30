import unittest
from fit import gate, policies, np


class Gate(unittest.TestCase):
    def test_agreement_and_sign(self):
        lock = dict(coef=[1], bias=0)
        np.testing.assert_array_equal(
            gate(np.array([0, 1, 1]), np.array([[2], [0], [2]]), lock),
            [False, False, True],
        )

    def test_reference_chain(self):
        x = np.zeros((3, 21))
        x[0, 1] = 1
        x[1:, 7] = 1
        x[1:, 10] = 1
        _, hit, _ = policies(x, dict(coef=[0] * 10, bias=1))
        self.assertEqual(hit.tolist(), [[0, 0, 0, 0, 0, 1]])
