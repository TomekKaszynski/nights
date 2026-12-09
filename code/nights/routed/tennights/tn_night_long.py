"""READY, NOT RUN (the lab's order of 20 Nov 23:36): TEN NIGHTS, EACH AT THE LENGTH THE ONE-DAY TEST POINTS TO. One day's ALONE
night from a fresh add-on, everything as tn_night.py (the routed night's recipe, batch 8, lr 2e-4, float32, torch seed
1120 before the add-on is made, each pass's order reshuffled by random.Random(1120)) except the length: the same passes
over the day's items as the 600-step test night had (600 steps / 26 batches = 23.08 passes), so
steps = round(600 / 26 * ceil(items / 8)): 738 for a day of 255-256 items, 600 for a day of 208.
Saves and resumes across holds (--budget seconds a hold), and saves a checkpoint every TN_EVERY (100) steps. Writes out_long/adapters/alone_d<day>.pt.
Device: TN_DEVICE (release default: wt_common.DEV, i.e. cuda, else mps, else cpu; the lab's long nights ran on 'cuda').
usage: tn_night_long.py <day> [--budget 900]"""
import json
import math
import os
import random
import sys
import time

import torch

import tn_common as N

C = N.C
sys.path.insert(0, os.path.dirname(N.ROUTED))
import lora  # noqa: E402

DEV = os.environ.get('TN_DEVICE', C.DEV)
EVERY = int(os.environ.get('TN_EVERY', '100'))   # a checkpoint every EVERY steps (a killed run loses at most that many)
LONG = os.path.join(N.DROUTED, 'tennights', 'out_long')   # release: under the data root


def main():
    day = int(sys.argv[1])
    budget = float(sys.argv[sys.argv.index('--budget') + 1]) if '--budget' in sys.argv else 900.0
    os.makedirs(os.path.join(LONG, 'adapters'), exist_ok=True)
    outp = os.path.join(LONG, 'adapters', f'alone_d{day}.pt')
    assert not os.path.exists(outp)
    ck = outp + '.ckpt'
    p = N.plan()
    ids = [i for f in p['days'][str(day)] for i in p['night'][f]]
    steps_total = round(600 / 26 * math.ceil(len(ids) / 8))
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
    mdl.config.use_cache = False
    mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    mdl.train()
    opt = torch.optim.AdamW([q for q in mdl.parameters() if q.requires_grad], lr=2e-4, weight_decay=0.0)
    rng = random.Random(1120)
    batches = []
    while len(batches) < steps_total:
        order = list(range(len(data)))
        rng.shuffle(order)
        batches += [order[s:s + 8] for s in range(0, len(order), 8)]
    batches = batches[:steps_total]
    step, log, spent = 0, [], 0.0
    if os.path.exists(ck):
        st = torch.load(ck, map_location='cpu')
        sd = st['lora']
        for i, layer in enumerate(mdl.model.layers):
            for t in lora.TARGETS:
                pn, chn = t.split('.')
                m = getattr(getattr(layer, pn), chn)
                m.A.data.copy_(sd[f'{i}.{t}.A'].to(m.A.device))
                m.B.data.copy_(sd[f'{i}.{t}.B'].to(m.B.device))
        opt.load_state_dict(st['opt'])
        step, log, spent = st['step'], st['log'], st['spent']
        print('resumed at step', step, flush=True)
    t0 = time.time()
    while step < steps_total:
        bt = [data[j] for j in batches[step]]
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
        hid = mdl.model(input_ids=ids_t.to(DEV), attention_mask=att.to(DEV), use_cache=False).last_hidden_state
        logits = mdl.lm_head(hid[torch.tensor(rows, device=hid.device), torch.tensor(cols, device=hid.device)])
        loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(tgt, device=logits.device))
        loss.backward()
        opt.step()
        opt.zero_grad()
        step += 1
        if step % 50 == 0:
            log.append(dict(step=step, loss=round(float(loss.detach()), 4), sec=round(spent + time.time() - t0, 1)))
        over = time.time() - t0 > budget
        if step < steps_total and (over or step % EVERY == 0):
            torch.save(dict(lora=lora.lora_state(mdl), opt=opt.state_dict(), step=step, log=log, spent=spent + time.time() - t0), ck + '.tmp')
            os.replace(ck + '.tmp', ck)
            print('checkpoint at step', step, 'of', steps_total, flush=True)
            if over:
                return
    torch.save(lora.lora_state(mdl), outp + '.tmp')
    os.replace(outp + '.tmp', outp)
    json.dump(dict(day=day, n_items=len(data), steps=step, passes=round(step / math.ceil(len(data) / 8), 2),
                   sec=round(spent + time.time() - t0, 1), log=log, device=DEV, written=C.now()), open(outp + '.json', 'w'), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    print('saved', os.path.basename(outp), step, 'steps', flush=True)


if __name__ == '__main__':
    main()
