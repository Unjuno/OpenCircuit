import unittest, runpy
from evaluate import select, np, json, Path


class Test(unittest.TestCase):
    def test_locked(self):
        old = runpy.run_path("../141/evaluate.py")["policies"]
        m = json.loads(Path("../136/choice.json").read_text())[0]
        x = np.random.default_rng(5).normal(size=(500, 5, 8))
        np.testing.assert_array_equal(select(x, list(range(3, 8))), old(x, m)[2])
        np.testing.assert_array_equal(select(x, [0, 2]), select(x[:, ::-1], [0, 2]))
