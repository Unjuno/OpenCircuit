from evaluate import policies, np, json, Path
import unittest


class Test(unittest.TestCase):
    def test_conf(self):
        m = json.loads(Path("../136/choice.json").read_text())[0]
        x = np.zeros((3, 5, 8))
        x[:, 0, :] = 1
        x[0, 1, 4] = 3
        x[0, 0, 5] = 10
        x[1, 1, 5] = 1.5
        self.assertEqual(policies(x, m)[2].tolist(), [4, 1, 1])
