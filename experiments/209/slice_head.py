import copy
import torch as t
from torch.nn import functional as F
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb
from descriptor import describe


class PromptHead(t.nn.Module):
    def __init__(self, net, alphabet, head=3):
        super().__init__()
        self.register_buffer("ids", t.tensor(sorted(alphabet)))
        self.register_buffer("emb", net.embed_in.weight[self.ids].detach().clone())
        self.norm = copy.deepcopy(net.layers[0].input_layernorm)
        self.rot = copy.deepcopy(net.rotary_emb)
        a = net.layers[0].attention
        d = a.head_size
        sl = slice(3 * d * head, 3 * d * head + 2 * d)
        self.register_buffer("w", a.query_key_value.weight[sl].detach().clone())
        self.register_buffer("b", a.query_key_value.bias[sl].detach().clone())
        self.scale = a.scaling
        self.requires_grad_(False)

    def forward(self, x):
        i = t.searchsorted(self.ids, x.contiguous())
        if (i >= len(self.ids)).any() or not t.equal(self.ids[i], x):
            raise ValueError("outside fixed alphabet")
        h = self.norm(self.emb[i])
        q, k = F.linear(h, self.w, self.b).unsqueeze(1).chunk(2, -1)
        pos = t.arange(x.shape[1])[None]
        q, k = apply_rotary_pos_emb(q, k, *self.rot(h, pos))
        scores = (q @ k.transpose(-1, -2)) * self.scale
        scores.masked_fill_(pos[:, None, :] > pos[:, :, None], -t.inf)
        return describe(scores.softmax(-1))
