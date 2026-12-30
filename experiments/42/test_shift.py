import sys, unittest
from vocabulary import shift

sys.path.insert(0, "../33")
from inputs import generate


class Test(unittest.TestCase):
    def test_shift(self):
        x = generate(37, 512)[:, 1]
        y = shift(x)
        for pos in [0, 2, 3, 5, 7, 8, 10, 12, 13, 15, 17, 18]:
            self.assertTrue((x[:, :, pos] != y[:, :, pos]).all())
        self.assertTrue(
            (
                x[:, :, [1, 4, 6, 9, 11, 14, 16]] == y[:, :, [1, 4, 6, 9, 11, 14, 16]]
            ).all()
        )
