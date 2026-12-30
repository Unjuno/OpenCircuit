from run import np, itertools, recover
import unittest


class Test(unittest.TestCase):
    def test_domain(self):
        bank = [
            x
            for x in itertools.combinations_with_replacement(range(10), 3)
            if len(set(x)) == 2
        ]
        rows = [p for x in bank for p in sorted(set(itertools.permutations(x)))]
        a = np.array(
            [[str(sorted(x)) for x in rows], [str(list(x[::-1])) for x in rows]]
        )[:, :, None]
        self.assertEqual(np.bincount(recover(a)[1]).tolist(), [27] * 10)
        a[1, 0] = a[1, 1]
        with self.assertRaises(AssertionError):
            recover(a)
