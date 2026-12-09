"""TEACHER WORDS: the model steps (run each through cpu_lock.py via run_turns.sh; every step is resumable).
  memgate                 one optimiser step on the 8 longest T323 lessons (memory path gate), saves nothing
  train <arm> <steps>     the night: a LoRA (the worked-answer night code's settings, ../s3_night.py) for a FIXED
                          number of optimiser steps of 8 lessons; factors saved to TEACH_OUT/night_<arm>_s<steps>.pt
  gate <arm> <steps>      after the night she answers 40 of the night's own questions (read prompt, cap 1,024)
  read <arm> <steps> | read plain 0     the 500 read items (400 fresh + 100 seven-object), cap 1,024
  reread <arm> <steps>    ADDENDUM 1: the answers that hit the 1,024 cap, again at cap 2,048 (own file)
A hold ends cleanly before T_HOLD seconds (exit 75 = come back for another turn; checkpoints keep the work)."""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import iv_common as C  # noqa: E402

ITEMS, _ = C.load_items()          # read from IV_OUT (items.json, read-only) ...
TOUT = os.environ.get('TEACH_OUT', os.path.join(HERE, 'teach_out'))
IDS_DIR = os.environ.get('IDS_DIR', os.path.join(HERE, 'ids'))
C.OUT = TOUT                        # ... and every file this result writes goes to TEACH_OUT
DEV = C.device()                    # release: the lab ran this on 'mps' (Apple GPU); CUDA / CPU also work

# THE NIGHT CODE'S SETTINGS (s3_night.py): rank 16, alpha 32, lr 2e-4, AdamW wd 0, 8 lessons a step, seed 1120,
# q/k/v/o/gate/up/down, loss only on the answer + end token. Changes for this mission (FROZEN_CHOICES_TEACHER.md):
# a fixed step count instead of epochs; MAXLEN 1280 so no lesson is cut (the longest is 1,258 tokens); a micro-batch
# holds at most 2 lessons and at most 2,048 padded tokens (memory only: the gradient of a step is the same sum).
R, ALPHA, LR, BS, SEED = 16, 32, 2e-4, 8, 1120
MAXLEN, MICRO_TOK = 1280, 2048
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
CAP = 1024
KW = dict(max_bs=32, bs_tokens=24000)
T0 = time.time()
HOLD = int(os.environ.get('T_HOLD', '1140'))
DEADLINE = T0 + HOLD - 60


def lessons(arm):
    return json.load(open(os.path.join(TOUT, 'lessons.json')))['arms'][arm]


def group(arm):
    """the item group of a night = the digits that end its name (T323 / B323 -> 323, T8_188 -> 188)."""
    import re
    return re.search(r'(\d+)$', arm).group(1)


def left():
    return DEADLINE - time.time()


def save_json(name, obj):
    p = os.path.join(TOUT, name)
    with open(p + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(p + '.tmp', p)


# ---------------------------------------------------------------- the night
def build(arm, tok):
    end = tok.convert_tokens_to_ids('<|im_end|>')
    data = []
    for x in lessons(arm):
        p = tok(C.chat(tok, f'Q: {x["q"]}'), add_special_tokens=False)['input_ids']
        y = tok(x['a'], add_special_tokens=False)['input_ids'] + [end]
        assert len(p) + len(y) <= MAXLEN, (arm, x['id'], len(p), len(y))
        data.append((p + y, [-100] * len(p) + y))
    return data


def schedule(n, steps):
    """The order of lessons: seeded shuffles of all n, one after another, cut into steps of 8."""
    rng = random.Random(SEED)
    stream = []
    while len(stream) < steps * BS:
        o = list(range(n))
        rng.shuffle(o)
        stream += o
    return [stream[k * BS:(k + 1) * BS] for k in range(steps)]


def micro(big):
    out, cur = [], []
    for ex in big:
        L = max([len(ex[0])] + [len(e[0]) for e in cur])
        if cur and (len(cur) >= 2 or L * (len(cur) + 1) > MICRO_TOK):
            out.append(cur)
            cur = []
        cur.append(ex)
    if cur:
        out.append(cur)
    return out


def setup_lora():
    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained(C.MODEL)
    mdl = AutoModelForCausalLM.from_pretrained(C.MODEL, dtype=torch.float32).to(DEV)
    mdl.requires_grad_(False)
    mdl.config.use_cache = False

    class LoRA(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.A = nn.Parameter(torch.empty(R, base.in_features, device=DEV))
            nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
            self.B = nn.Parameter(torch.zeros(base.out_features, R, device=DEV))
            self.scale = ALPHA / R

        def forward(self, x):
            return self.base(x) + ((x.to(self.A.dtype) @ self.A.t() @ self.B.t()) * self.scale).to(x.dtype)

    wrapped = {}
    for name, mod in list(mdl.named_modules()):
        for t in TARGETS:
            if hasattr(mod, t) and isinstance(getattr(mod, t), nn.Linear):
                lo = LoRA(getattr(mod, t))
                setattr(mod, t, lo)
                wrapped[f'{name}.{t}'] = lo
    params = [p for lo in wrapped.values() for p in (lo.A, lo.B)]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    return tok, mdl, wrapped, opt


def one_step(tok, mdl, opt, big):
    import torch
    ntok = sum(sum(1 for v in y if v != -100) for _, y in big)
    opt.zero_grad()
    tot = 0.0
    for b in micro(big):
        L = max(len(x) for x, _ in b)
        ids = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
        lab = torch.full((len(b), L), -100, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for r, (x, y) in enumerate(b):
            ids[r, :len(x)] = torch.tensor(x)
            lab[r, :len(y)] = torch.tensor(y)
            att[r, :len(x)] = 1
        h = mdl.model(input_ids=ids.to(DEV), attention_mask=att.to(DEV)).last_hidden_state[:, :-1]
        tgt = lab[:, 1:].to(DEV)
        keep = tgt != -100
        logits = mdl.lm_head(h[keep]).float()
        loss = torch.nn.functional.cross_entropy(logits, tgt[keep], reduction='sum') / max(1, ntok)
        loss.backward()
        tot += float(loss.detach())
        del logits, loss, h
    opt.step()
    if DEV == 'mps':
        torch.mps.empty_cache()
    return tot


def memgate():
    import torch
    tok, mdl, wrapped, opt = setup_lora()
    data = build('T323', tok)
    big = sorted(data, key=lambda d: -len(d[0]))[:8]
    t = time.time()
    loss = one_step(tok, mdl, opt, big)
    rep = dict(written=C.now(), lessons=[len(x) for x, _ in big], micro=[len(m) for m in micro(big)],
               loss=round(loss, 4), seconds=round(time.time() - t, 1),
               mps_driver_gb=(round(torch.mps.driver_allocated_memory() / 2 ** 30, 2) if DEV == 'mps' else None),
               mps_current_gb=(round(torch.mps.current_allocated_memory() / 2 ** 30, 2) if DEV == 'mps' else None))
    save_json('memgate.json', rep)
    print(json.dumps(rep))


def train(arm, steps):
    import torch
    tag = f'{arm}_s{steps}'
    final = os.path.join(TOUT, f'night_{tag}.pt')
    if os.path.exists(final):
        print('done already', tag)
        return 0
    tok, mdl, wrapped, opt = setup_lora()
    data = build(arm, tok)
    sched = schedule(len(data), steps)
    ck = os.path.join(TOUT, f'ckpt_{tag}.pt')
    start, log = 0, []
    if os.path.exists(ck):
        st = torch.load(ck)
        for k, lo in wrapped.items():
            lo.A.data.copy_(st['A'][k].to(DEV))
            lo.B.data.copy_(st['B'][k].to(DEV))
        opt.load_state_dict(st['opt'])
        start, log = st['step'], st['log']
        print(tag, 'resumed at step', start, flush=True)

    def checkpoint(k):
        st = dict(A={n: lo.A.detach().cpu() for n, lo in wrapped.items()},
                  B={n: lo.B.detach().cpu() for n, lo in wrapped.items()},
                  opt=opt.state_dict(), step=k, log=log)
        torch.save(st, ck + '.tmp')
        os.replace(ck + '.tmp', ck)

    mdl.train()
    t, per = time.time(), 15.0
    for k in range(start, steps):
        if left() < 3 * per + 30:
            checkpoint(k)
            print(tag, 'hold ends: checkpoint at step', k, C.now(), flush=True)
            return 75
        t1 = time.time()
        loss = one_step(tok, mdl, opt, [data[i] for i in sched[k]])
        per = max(per * 0.5, time.time() - t1) if k > start else time.time() - t1
        log.append((k + 1, round(loss, 4), round(time.time() - t1, 1)))
        if (k + 1) % 10 == 0:
            print(tag, 'step', k + 1, '/', steps, 'loss', round(loss, 4), round(time.time() - t), 's', C.now(), flush=True)
            checkpoint(k + 1)
    fac = {n: dict(A=lo.A.detach().cpu(), B=lo.B.detach().cpu(), scale=lo.scale) for n, lo in wrapped.items()}
    torch.save(fac, final + '.tmp')
    os.replace(final + '.tmp', final)
    seen = [i for s in sched for i in s]
    save_json(f'night_{tag}.json', dict(written=C.now(), arm=arm, lessons=len(data), steps=steps, batch=BS, lr=LR,
                                        rank=R, alpha=ALPHA, maxlen=MAXLEN, seed=SEED,
                                        passes=round(len(seen) / len(data), 2),
                                        answer_tokens_trained=sum(sum(1 for v in data[i][1] if v != -100) for i in seen),
                                        loss_log=log))
    if os.path.exists(ck):
        os.remove(ck)
    print(tag, 'night written', C.now(), flush=True)
    return 0


def load_night(arm, steps):
    """bf16 model with the night merged in: W + (B @ A) * scale, computed in fp32, then cast (as load_with_night)."""
    import torch
    tok, mdl = C.model('bf16')
    if arm == 'plain':
        return tok, mdl
    fac = torch.load(os.path.join(TOUT, f'night_{arm}_s{steps}.pt'))
    sd = dict(mdl.named_parameters())
    with torch.no_grad():
        for n, f in fac.items():
            w = sd[n + '.weight']
            d = (f['B'].float() @ f['A'].float()) * f['scale']
            w.copy_((w.float() + d.to(w.device)).to(w.dtype))
    return tok, mdl


def answer(fname, ids, arm, steps, cap=CAP, chunk=32, per=240.0):
    jobs = [(i, ITEMS[i], C.user_cot('A', ITEMS[i])) for i in ids]
    done = {r['key'] for r in C.read_rows(fname)}
    todo = [j for j in jobs if j[0] not in done]
    if not todo:
        return 0
    load_night(arm, steps)
    for s in range(0, len(todo), chunk):
        if left() < 1.5 * per:
            print(fname, 'hold ends at', s, '/', len(todo), C.now(), flush=True)
            return 75
        t = time.time()
        C.run_texts(fname, todo[s:s + chunk], max_new=cap, chunk=chunk, **KW)
        per = time.time() - t
    return 0


def read_name(arm, steps, cap=CAP):
    """cap 1,024: read_plain.jsonl / read_<arm>_s<steps>.jsonl; ADDENDUM 1 (cap 2,048, only the answers that hit the
    1,024 cap): read2048_plain.jsonl / read2048_<arm>_s<steps>.jsonl (the 1,024 files are never touched)."""
    pre = 'read' if cap == CAP else f'read{cap}'
    return f'{pre}_plain.jsonl' if arm == 'plain' else f'{pre}_{arm}_s{steps}.jsonl'


def check_read_ids():
    ri = json.load(open(os.path.join(TOUT, 'read_ids.json')))
    sealed = json.load(open(os.path.join(IDS_DIR, 'sealed.json')))
    sid = {i for f in sealed['sealed'] for i in sealed['sealed'][f]}
    ids = ri['read400'] + ri['seven100']
    les = {x['id'] for v in json.load(open(os.path.join(TOUT, 'lessons.json')))['arms'].values() for x in v}
    assert len(ids) == 500 and not (set(ids) & sid) and not (set(ids) & les), 'read ids touch sealed or lessons'
    return ids


def main():
    cmd = sys.argv[1]
    if cmd == 'memgate':
        return memgate()
    arm, steps = sys.argv[2], int(sys.argv[3])
    if cmd == 'train':
        return train(arm, steps)
    if cmd == 'gate':
        g = json.load(open(os.path.join(TOUT, 'gate_ids.json')))['gate'][group(arm)]
        return answer(f'gate_{arm}_s{steps}.jsonl', g, arm, steps)
    if cmd == 'read':
        ids = check_read_ids()
        return answer(read_name(arm, steps), ids, arm, steps)
    if cmd == 'reread':  # ADDENDUM 1: every answer that hit the 1,024 cap, again at 2,048, same code path, greedy
        ids = set(check_read_ids())
        cut = [r['key'] for r in C.read_rows(read_name(arm, steps)) if r['cap']]
        assert set(cut) <= ids and len(C.read_rows(read_name(arm, steps))) == 500
        return answer(read_name(arm, steps, 2048), cut, arm, steps, cap=2048, chunk=16, per=400.0)
    if cmd == 'reread7':  # the lab, 21 Nov ~00:45: ADDENDUM 1 for the seven-object items only (same file, same code)
        ri = json.load(open(os.path.join(TOUT, 'read_ids.json')))
        seven = set(ri['seven100'])
        rows = C.read_rows(read_name(arm, steps))
        assert len(rows) == 500
        cut = [r['key'] for r in rows if r['cap'] and r['key'] in seven]
        return answer(read_name(arm, steps, 2048), cut, arm, steps, cap=2048, chunk=16, per=400.0)
    raise SystemExit('unknown command')


if __name__ == '__main__':
    sys.exit(main() or 0)
