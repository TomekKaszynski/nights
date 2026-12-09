"""HIS ARM, THE SUM (no data, no model run): after night 10, the ten ALONE add-ons' weight changes summed into ONE add-on.
Each add-on adds 2 * B_d A_d (alpha / rank = 32 / 16) to a weight; concatenating the ten (A stacked: 160 x in; B side by
side: out x 160) with alpha 320 / rank 160 (scale 2) adds exactly the sum of the ten changes (all awake at once)."""
import os

import torch

import tn_common as N


def main():
    out = N.adapter('sum')
    assert not os.path.exists(out)
    sds = [torch.load(N.adapter('alone', day=d), map_location='cpu') for d in range(1, 11)]
    keys = sorted({k[:-2] for k in sds[0]})
    s = {}
    for k in keys:
        s[k + '.A'] = torch.cat([sd[k + '.A'] for sd in sds], 0)
        s[k + '.B'] = torch.cat([sd[k + '.B'] for sd in sds], 1)
    torch.save(s, out)
    k0 = keys[0]
    x = torch.randn(3, s[k0 + '.A'].shape[1])
    lhs = (x @ s[k0 + '.A'].T) @ s[k0 + '.B'].T
    rhs = sum((x @ sd[k0 + '.A'].T) @ sd[k0 + '.B'].T for sd in sds)
    print('saved', out, 'rank', s[k0 + '.A'].shape[0], 'check: sum of ten = concatenation, max diff', float((lhs - rhs).abs().max()))


if __name__ == '__main__':
    main()
