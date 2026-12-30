import unittest
from run import t, scales, transform, select, np


class Head(unittest.TestCase):
    def test_index(self):
        z = scales(19, 0)
        x = t.ones(1, 1, 576)
        y = transform(z[2])(None, (x,))[0]
        self.assertTrue((y[:, :, 64:128] == 0).all())
        self.assertEqual(y.sum(), 512)
        a = np.zeros((30, 9))
        a[2, 1] = -9
        self.assertEqual(select(a)[1], [19, 2])

    def test_two_steps(self):
        from transformers import LlamaConfig, LlamaForCausalLM
        from run import month

        t.manual_seed(21901)
        cfg = LlamaConfig(
            hidden_size=576,
            num_attention_heads=9,
            num_key_value_heads=3,
            num_hidden_layers=1,
            intermediate_size=128,
            vocab_size=32,
        )
        m = LlamaForCausalLM(cfg).double().eval().requires_grad_(False)
        ids = t.tensor([[2, 3, 4]])

        def forward(z):
            kv = m.model(ids[:, :2], use_cache=True).past_key_values
            return month(m, ids[:, 2:], kv, z)

        z = t.ones((1, 9), dtype=t.double, requires_grad=True)
        y = forward(z)
        g = t.autograd.grad(y[:, :, 0].sum(), z)[0]
        step = t.zeros_like(z)
        # RMSNorm uses fp32 internally, even with double parameters.
        for eps in (1e-3, 3e-3):
            step[0, 4] = eps
            plus, minus = forward(z.detach() + step), forward(z.detach() - step)
            self.assertTrue(t.equal(plus.argmax(-1), minus.argmax(-1)))
            t.testing.assert_close(
                g[0, 4], (plus - minus)[:, :, 0].sum() / (2 * eps), atol=1e-4, rtol=1e-4
            )
        self.assertTrue(
            all(not l.self_attn.o_proj._forward_pre_hooks for l in m.model.layers)
        )
