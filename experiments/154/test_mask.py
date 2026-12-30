import torch, unittest
from prompts import mask


class Test(unittest.TestCase):
    def test_hook(self):
        m = torch.nn.Identity()
        x = torch.ones(2, 9, 576)
        h = m.register_forward_hook(mask(3))
        y = m(x)
        h.remove()
        self.assertEqual(y[:, -3:].sum(), 0)
        self.assertTrue(torch.equal(y[:, :6], x[:, :6]))
        self.assertTrue((m(x) == 1).all())
