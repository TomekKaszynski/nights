"""THE NIGHT on the 800 night items (out/split.json): the table build's night recipe unchanged (../night.py): Qwen's chat
template, user `Q: <item>`, assistant `<right answer>` (public fields only: no model-written text), loss on the
answer and its end mark, LoRA rank 16 / alpha 32 on q, k, v, o, gate, up, down of all 28 blocks, AdamW lr 2e-4 (the
CoT dev pick), 2 epochs, batch 8, float32, order seeded 1120. usage: night_rt.py out/night_800.pt"""
import json
import os
import random
import sys
import time

import torch

import rt_common as R

C = R.C
sys.path.insert(0, os.path.dirname(R.HERE))
import lora  # noqa: E402


def main():
    outp = sys.argv[1]
    assert not os.path.exists(outp)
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
    assert 'Give only' not in tok.decode(data[0][0]) and 'Think step' not in tok.decode(data[0][0])
    lora.wrap(mdl)
    mdl.config.use_cache = False
    mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    mdl.train()
    opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
    rng = random.Random(R.SEED)
    t0, step, log = time.time(), 0, []
    for ep in range(2):
        order = list(range(len(data)))
        rng.shuffle(order)
        for s in range(0, len(order), 8):
            bt = [data[j] for j in order[s:s + 8]]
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
            hid = mdl.model(input_ids=ids_t.to(C.DEV), attention_mask=att.to(C.DEV), use_cache=False).last_hidden_state
            logits = mdl.lm_head(hid[torch.tensor(rows, device=hid.device), torch.tensor(cols, device=hid.device)])
            loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(tgt, device=logits.device))
            loss.backward()
            opt.step()
            opt.zero_grad()
            step += 1
            if step % 25 == 0:
                log.append(dict(step=step, epoch=ep, loss=round(float(loss), 4), sec=round(time.time() - t0, 1)))
                print(log[-1], flush=True)
    torch.save(lora.lora_state(mdl), outp)
    json.dump(dict(n_items=len(data), steps=step, sec=round(time.time() - t0, 1), log=log, written=C.now(),
                   example_training_text=tok.decode(data[0][0] + data[0][1])), open(outp + '.json', 'w'), indent=1)
    print('saved', outp, round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
