import unittest
import torch
from intervention import match


class Test(unittest.TestCase):
    def test_local(self):
        d = torch.tensor([[1.0, 4.0, 1.0], [2.0, 2.0, 2.0]])
        r = torch.tensor([[3.0, 9.0, 3.0], [3.0, 4.0, 5.0]])
        torch.testing.assert_close(
            match(d, r), torch.tensor([[-2.0, 4.0, -2.0], [0.0, 0.0, 0.0]])
        )
        torch.testing.assert_close(match(d + 5, r + 7), match(d, r))
