from run import t, replace
from types import SimpleNamespace
import unittest


class Patch(unittest.TestCase):
    def test_range(self):
        def cache(v):
            return SimpleNamespace(
                **{
                    k: [t.full((1, 3, 4, 64), v) for _ in range(30)]
                    for k in ["key_cache", "value_cache"]
                }
            )

        a, b = cache(0), cache(1)
        replace(a, b, 10, None)
        for i in range(30):
            self.assertEqual(a.key_cache[i].sum(), 192 * int(10 <= i < 20))
            self.assertEqual(a.value_cache[i][:, :, :-1].sum(), 0)
