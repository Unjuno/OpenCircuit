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

    def test_resampling(self):
        from evaluate import bounds, np

        x = np.ones((10, 32))
        np.testing.assert_array_equal(bounds(x), [1.0, 1.0])
        x[:, 16:] = -1
        np.testing.assert_array_equal(bounds(x), [0.0, 0.0])
