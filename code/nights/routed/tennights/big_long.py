"""THE CONTROL: ONE BIG NIGHT AT THE SAME DOSE AS THE TEN LONG NIGHTS. The frozen night's recipe exactly as
night_resume.py runs it (bare `Q: <item>` -> the public answer + <|im_end|>; batch 8; AdamW lr 2e-4, weight decay 0;
float32; LoRA rank 16 / alpha 32 on q/k/v/o/gate/up/down; gradient checkpointing; lm_head at the answer positions only;
the order of each pass reshuffled by random.Random(rt_common.SEED) pass after pass; torch seed set by rowrun.py before
the add-on is made), ONLY LONGER: the passes continue until STEPS (6,966) steps. The device comes from TN_DEVICE
(cuda on the card). Resumable: a checkpoint (the add-on, the optimizer, the step) every TN_EVERY (100) steps; rerunning
the same command resumes from it. usage (through rowrun.py, row = the folder with split.json):
rowrun.py <row> --torch_seed 1120 tennights/big_long.py <out adapter path> [--steps 6966]"""
import json
import math
import os
import random
import sys
import time

import torch

import rt_common as R

C = R.C
sys.path.insert(0, os.path.dirname(R.HERE))
import lora  # noqa: E402

DEV = os.environ.get('TN_DEVICE', C.DEV)
EVERY = int(os.environ.get('TN_EVERY', '100'))


def main():
    outp = sys.argv[1]
    steps_total = int(sys.argv[sys.argv.index('--steps') + 1]) if '--steps' in sys.argv else 6966
    assert not os.path.exists(outp)
    ck = outp + '.ckpt'
    items, _ = C.load_items()
    ids = R.load('split.json')['night']
    tok, mdl = C.model('fp32')
    im_end = tok.convert_tokens_to_ids('<|im_end|>')
    data = []
    for i in ids:
        it = items[i]
        p = tok(C.chat(tok, C.user_text('bare', it)), add_special_tokens=False)['input_ids']
        a = tok(it['target'], add_special_tokens=False)['input_ids'] + [im_end]
        data.append((p, a))
    lora.wrap(mdl)
    mdl.config.use_cache = False
    mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    mdl.train()
    params = [p for p in mdl.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    rng = random.Random(R.SEED)
    per_pass = math.ceil(len(data) / 8)
    batches = []
    for ep in range(math.ceil(steps_total / per_pass)):
        order = list(range(len(data)))
        rng.shuffle(order)
        batches += [(ep, order[s:s + 8]) for s in range(0, len(order), 8)]
    batches = batches[:steps_total]
    step, log, spent = 0, [], 0.0
    if os.path.exists(ck):
        st = torch.load(ck, map_location='cpu')
        sd = st['lora']
        for i, layer in enumerate(mdl.model.layers):
            for t in lora.TARGETS:
                pn, ch = t.split('.')
                m = getattr(getattr(layer, pn), ch)
                m.A.data.copy_(sd[f'{i}.{t}.A'].to(m.A.device))
                m.B.data.copy_(sd[f'{i}.{t}.B'].to(m.B.device))
        opt.load_state_dict(st['opt'])
        step, log, spent = st['step'], st['log'], st['spent']
        print('resumed at step', step, flush=True)
    t0 = time.time()
    while step < len(batches):
        ep, idx = batches[step]
        bt = [data[j] for j in idx]
        ml = max(len(p) + len(a) for p, a in bt)
        ids_t = torch.full((len(bt), ml), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(bt), ml), dtype=torch.long)
        rows, cols, tgt = [], [], []
        for r, (p, a) in enumerate(bt):
            x = p + a
            ids_t[r, :len(x)] = torch.tensor(x)
            att[r, :len(x)] = 1
            for j in range(len(a)):
                rows.append(r)
                cols.append(len(p) + j - 1)
                tgt.append(a[j])
        hid = mdl.model(input_ids=ids_t.to(DEV), attention_mask=att.to(DEV), use_cache=False).last_hidden_state
        logits = mdl.lm_head(hid[torch.tensor(rows, device=hid.device), torch.tensor(cols, device=hid.device)])
        loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(tgt, device=logits.device))
        loss.backward()
        opt.step()
        opt.zero_grad()
        step += 1
        if step % 25 == 0:
            log.append(dict(step=step, epoch=ep, loss=round(float(loss.detach()), 4), sec=round(spent + time.time() - t0, 1)))
            print(log[-1], flush=True)
        if step < len(batches) and step % EVERY == 0:
            torch.save(dict(lora=lora.lora_state(mdl), opt=opt.state_dict(), step=step, log=log, spent=spent + time.time() - t0), ck + '.tmp')
            os.replace(ck + '.tmp', ck)
            print('checkpoint at step', step, 'of', len(batches), flush=True)
    torch.save(lora.lora_state(mdl), outp + '.tmp')
    os.replace(outp + '.tmp', outp)
    json.dump(dict(n_items=len(data), steps=step, passes=round(step / per_pass, 2), sec=round(spent + time.time() - t0, 1), log=log,
                   written=C.now(), device=DEV, example_training_text=tok.decode(data[0][0] + data[0][1])), open(outp + '.json', 'w'), indent=1)
    if os.path.exists(ck):
        os.remove(ck)
    print('saved', outp, step, 'steps', flush=True)


if __name__ == '__main__':
    main()
