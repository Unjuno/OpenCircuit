import unittest
from deploy import greedy
from run import t, np, batch
from transformers import LlamaForCausalLM, LlamaConfig


class Deploy(unittest.TestCase):
    def test_mixed_actions(self):
        t.manual_seed(22301)
        t.set_num_threads(1)
        cfg = LlamaConfig(
            num_hidden_layers=24,
            num_attention_heads=9,
            num_key_value_heads=3,
            hidden_size=576,
            intermediate_size=32,
            vocab_size=48,
        )
        m = LlamaForCausalLM(cfg).eval().requires_grad_(False)
        x = t.tensor([[1, 2, 3], [2, 3, 4]])
        projection = t.tensor(np.zeros((576, 16)))
        counter = batch(m, x, [[207, 1], [207, 2]], projection)
        model = dict(
            rescue=dict(w=[0] * 18 + [1], bias=0),
            harm=dict(w=[0] * 19, bias=0),
            threshold=0,
        )
        ids, take = greedy(m, x, [-1.0, 1.0], model)
        np.testing.assert_array_equal(take, [False, True])
        np.testing.assert_array_equal(ids[:, :4], counter[:, :4])
        np.testing.assert_array_equal(
            ids[:, 4:], np.vstack([counter[0, 4:6], counter[1, 6:8]])
        )
        self.assertFalse(m.model.layers[23].self_attn.o_proj._forward_pre_hooks)
