from run import blend, t
import unittest


class Blend(unittest.TestCase):
    def test_half(self):
        a = t.tensor([1.0, 3.0])
        b = t.tensor([5.0, 7.0])
        self.assertEqual(blend(a, b, None).tolist(), [3.0, 5.0])
        self.assertEqual(blend(a, b, [1, 0]).tolist(), [4.0, 4.0])
        self.assertEqual(a.tolist(), [1.0, 3.0])

    def test_actual_hook(self):
        from run import step
        from transformers import LlamaConfig, LlamaForCausalLM

        t.manual_seed(23301)
        config = LlamaConfig(
            num_hidden_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
            vocab_size=32,
        )
        m = LlamaForCausalLM(config).eval()
        with t.no_grad():
            ids = t.tensor([[1, 2, 3]])
            save = []
            ref = step(m, None, ids, 0, save)
            self.assertEqual(len(save), 1)
            same = step(m, None, ids, 0, save)
            t.testing.assert_close(ref, same)
            changed = step(m, None, ids, 0, [-save[0]])
            self.assertFalse(t.allclose(ref, changed))
            self.assertFalse(m.model.layers[0].self_attn.o_proj._forward_hooks)
