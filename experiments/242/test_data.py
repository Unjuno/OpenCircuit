from addition import crossed, key
import unittest


class Test(unittest.TestCase):
    def test_cross(self):
        rows = list(crossed())
        self.assertEqual(len(set(q for q, y, c in rows)), 320)
        self.assertEqual(len(set(q.rsplit("\n", 1)[0] for q, y, c in rows)), 10)
        for i, (q, y, c) in enumerate(rows):
            self.assertEqual(key(q), key(rows[i % 32][0]))
            self.assertEqual(c, i % 32 >= 16)
            self.assertEqual(int(y), sum(key(q)))
            self.assertNotIn(key(q), [key(s) for s in q.splitlines()[:-1]])

    def test_grid(self):
        from evaluate import bounds, np

        d = np.ones((10, 32, 4))
        d[:, :, 2] = 0
        d[:, 16:, 3] = -1
        np.testing.assert_array_equal(bounds(d), [[1, 1, 0, 0], [1, 1, 0, 0]])
