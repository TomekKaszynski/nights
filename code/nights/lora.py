"""A hand-written LoRA (no peft in the env): rank 16, alpha 32, on q, k, v, o, gate, up, down of all 28 blocks
(the sibling's night recipe, so the two nights differ only in what they are read beside)."""
import math

import torch
import torch.nn as nn

TARGETS = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
           'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=32):
        super().__init__()
        self.base = base
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + ((x @ self.A.T.to(x.dtype)) @ self.B.T.to(x.dtype)) * self.scale


def wrap(mdl, r=16, alpha=32):
    for p in mdl.parameters():
        p.requires_grad_(False)
    mods = {}
    for i, layer in enumerate(mdl.model.layers):
        for t in TARGETS:
            parent_name, child = t.split('.')
            parent = getattr(layer, parent_name)
            lin = getattr(parent, child)
            if isinstance(lin, LoRALinear):
                continue
            new = LoRALinear(lin, r, alpha)
            setattr(parent, child, new)
            mods[f'{i}.{t}'] = new
    return mods


def lora_state(mdl):
    out = {}
    for i, layer in enumerate(mdl.model.layers):
        for t in TARGETS:
            parent_name, child = t.split('.')
            m = getattr(getattr(layer, parent_name), child)
            out[f'{i}.{t}.A'] = m.A.detach().cpu()
            out[f'{i}.{t}.B'] = m.B.detach().cpu()
    return out


def attach(mdl, path):
    sd = torch.load(path, map_location='cpu')
    wrap(mdl)
    for i, layer in enumerate(mdl.model.layers):
        for t in TARGETS:
            parent_name, child = t.split('.')
            m = getattr(getattr(layer, parent_name), child)
            m.A.data.copy_(sd[f'{i}.{t}.A'].to(m.A.device))
            m.B.data.copy_(sd[f'{i}.{t}.B'].to(m.B.device))
    mdl.eval()
