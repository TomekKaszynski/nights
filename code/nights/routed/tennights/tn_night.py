"""TEN NIGHTS: ONE NIGHT. The routed night's recipe (night_rt.py) unchanged: chat template, user `Q: <item>`, assistant
the public right answer, loss on the answer and its end mark, LoRA rank 16 / alpha 32 on all seven matrices of the 28
blocks, AdamW lr 2e-4 (a fresh optimizer every night), batch 8, float32, 2 passes over the night's items, the order of
each pass from random.Random(1120). The same steps per item as the 150+ night.
- alone <day>: a fresh add-on (torch seed 1120 before it is made) on that day's night items.
- stacked / stacked_rev <k> (k >= 2): the arm's add-on after night k-1, trained on day order[k-1]'s night items.
- replay / replay_rev <k> (k >= 2): the arm's add-on after night k-1, trained on day order[k-1]'s night items + the
  plan's replay draw of earlier days' night items.
usage: tn_night.py <arm> <k or day>"""
import json
import os
import random
import sys
import time

import torch

import tn_common as N

C = N.C
sys.path.insert(0, os.path.dirname(N.ROUTED))
import lora  # noqa: E402


def main():
    arm, k = sys.argv[1], int(sys.argv[2])
    p = N.plan()
    if arm == 'alone':
        day, init = k, None
        outp = N.adapter('alone', day=day)
        ids = [i for f in p['days'][str(day)] for i in p['night'][f]]
    else:
        assert k >= 2 and arm in ('stacked', 'stacked_rev', 'replay', 'replay_rev')
        day = N.order(arm)[k - 1]
        init = N.adapter(arm, k=k - 1)
        outp = N.adapter(arm, k=k)
        ids = [i for f in p['days'][str(day)] for i in p['night'][f]]
        if arm.startswith('replay'):
            ids = ids + p['replay'][f'{arm}_n{k}']
    assert not os.path.exists(outp), outp
    if init:
        assert os.path.exists(init), ('the night before is missing', init)
    items, _ = C.load_items()
    tok, mdl = C.model('fp32')
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    data = []
    for i in ids:
        it = items[i]
        q = tok(C.chat(tok, C.user_text('bare', it)), add_special_tokens=False)['input_ids']
        a = tok(it['target'], add_special_tokens=False)['input_ids'] + [im_end]
        data.append((q, a))
    torch.manual_seed(1120)
    lora.wrap(mdl)
    if init:
        N.load_into(mdl, init)
    mdl.config.use_cache = False
    mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    mdl.train()
    opt = torch.optim.AdamW([q for q in mdl.parameters() if q.requires_grad], lr=2e-4, weight_decay=0.0)
    rng = random.Random(1120)
    t0, step, log = time.time(), 0, []
    for ep in range(2):
        order = list(range(len(data)))
        rng.shuffle(order)
        for s in range(0, len(order), 8):
            bt = [data[j] for j in order[s:s + 8]]
            ml = max(len(q) + len(a) for q, a in bt)
            ids_t = torch.full((len(bt), ml), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(bt), ml), dtype=torch.long)
            rows, cols, tgt = [], [], []
            for r, (q, a) in enumerate(bt):
                x = q + a
                ids_t[r, :len(x)] = torch.tensor(x)
                att[r, :len(x)] = 1
                for j in range(len(a)):
                    rows.append(r)
                    cols.append(len(q) + j - 1)
                    tgt.append(a[j])
            hid = mdl.model(input_ids=ids_t.to(C.DEV), attention_mask=att.to(C.DEV), use_cache=False).last_hidden_state
            logits = mdl.lm_head(hid[torch.tensor(rows, device=hid.device), torch.tensor(cols, device=hid.device)])
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(tgt, device=logits.device))
            loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 16 == 0:
                log.append(dict(step=step, epoch=ep, loss=round(float(loss.detach()), 4), sec=round(time.time() - t0, 1)))
    torch.save(lora.lora_state(mdl), outp + '.tmp')
    os.replace(outp + '.tmp', outp)
    json.dump(dict(arm=arm, k=k, day=day, init=init, n_items=len(data), steps=step, sec=round(time.time() - t0, 1), log=log,
                   written=C.now()), open(outp + '.json', 'w'), indent=1)
    print('saved', os.path.basename(outp), 'day', day, len(data), 'items', step, 'steps', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
