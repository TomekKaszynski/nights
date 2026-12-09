"""THE WATCHER'S KEYS (the lossless read, round 2; plan in STATE_PORT_08B_1120.md, section of 21 Nov ~20:45).
A key scores every stored entry against a question; the watcher takes the TOP ONE. Five keys, all on the plain body's
layer-14 states (Qwen3-0.6B in torch, every add-on asleep) except the plain text one:
  mean     today's key: the mean over the text's tokens (first dropped), centred by the inner voice's centre
  last     the state at the last token, centred by the store's mean last state
  idfmean  the mean with each token weighted by its rarity across the store (idf of the token id), store-centred
  maxsim   for each question token its best cosine with any token of the entry, rarity-weighted over the question
  text     the share of the question's rare-word weight (idf over lowercase words) that is in the entry
Offline:  PY keys.py --run lossless_full_s1122_store --seed 1122   (takes the Mac's model lock) -> the table + the pick."""
import json
import math
import os
import re
import sys
from collections import Counter

import numpy as np

sys.dont_write_bytecode = True
WORD = re.compile(r'[a-z0-9]+')
KEYS = ('mean', 'last', 'idfmean', 'maxsim', 'text', 'raremean', 'rarecount', 'lamp')
LAMP = os.environ.get('LAMP_DIR', 'sentence-transformers/all-MiniLM-L6-v2')   # release: the open lamp (Apache-2.0), a folder or its hub id; the lab's copy: revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41   # round 3: an open sentence model (Apache-2.0)
RARE = 0.10          # a word / token is rare if it is in at most 10% of the stored entries (amendment, 21 Nov ~20:52)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)


def token_states(tb, texts, bs=8, layer=14):
    """per text: (token ids, layer-14 states), the first token dropped as in the watcher's mean; every add-on asleep."""
    torch = tb.torch
    if tb.awake is not None:
        tb.sleep()
    keep = (tb.past, tb.fed)
    tb.tok.padding_side = 'right'
    out = []
    for i in range(0, len(texts), bs):
        chunk = [t[:6000] for t in texts[i:i + bs]]
        b = tb.tok(chunk, return_tensors='pt', padding=True, add_special_tokens=False)
        with torch.no_grad():
            h = tb.mdl.model(input_ids=b['input_ids'].to(os.environ.get('CHAT_DEVICE', 'mps')), attention_mask=b['attention_mask'].to(os.environ.get('CHAT_DEVICE', 'mps')),
                             output_hidden_states=True, use_cache=False).hidden_states[layer].float().cpu().numpy()
        for r in range(len(chunk)):
            n = int(b['attention_mask'][r].sum())
            ids = b['input_ids'][r, :n].tolist()
            s = 1 if n > 1 else 0
            out.append((ids[s:], h[r, s:n].copy()))
    tb.past, tb.fed = keep
    return out


class Lamp:
    """the open sentence model, on the CPU: mean over its tokens, then unit length (its own 1_Pooling + Normalize)."""
    def __init__(self, path=LAMP):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.m = AutoModel.from_pretrained(path).eval()

    def encode(self, texts, bs=64):
        torch = self.torch
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok(list(texts[i:i + bs]), padding=True, truncation=True, max_length=256, return_tensors='pt')
            with torch.no_grad():
                h = self.m(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 384), np.float32)


class Key:
    def __init__(self, name, mu, only_questions=False, lamp=None):
        assert name in KEYS, name
        self.name, self.mu, self.only_q = name, mu.astype(np.float32), only_questions
        self.lamp = (lamp or Lamp()) if name == 'lamp' else None
        self.ids, self.H, self.words, self.kinds, self.LV = [], [], [], [], []

    def encode(self, tb, texts):
        """what this key needs of each text: the lamp's vector, or her layer-14 token states."""
        if self.name == 'lamp':
            return list(self.lamp.encode(texts))
        return token_states(tb, texts)

    def add(self, texts, states, kinds=None):
        kinds = kinds or ['?'] * len(texts)
        for t, st, kd in zip(texts, states, kinds):
            if self.name == 'lamp':
                self.LV.append(np.asarray(st, np.float32))
                self.ids.append([0])
                self.H.append(np.zeros((1, 1), np.float32))
            else:
                ids, H = st
                self.ids.append(list(ids))
                self.H.append(H.astype(np.float32))
            self.words.append(set(WORD.findall(t.lower())))
            self.kinds.append(kd)
        self._build()

    def scores(self, text, state):
        sc = self._scores(text, state)
        if self.only_q:                         # the stored questions only: her own replies are never a match
            sc = np.where(np.array([k == 'own' for k in self.kinds]), -1e9, sc).astype(np.float32)
        return sc

    def _idf_t(self, tid):
        return math.log((self.N + 1) / (self.df_t.get(tid, 0) + 1))

    def _idf_w(self, w):
        return math.log((self.N + 1) / (self.df_w.get(w, 0) + 1))

    def _pool(self, ids, H):
        if self.name == 'mean':
            return H.mean(0) - self.mu
        if self.name == 'last':
            return H[-1]
        if self.name == 'raremean':
            m = np.array([self.df_t.get(t, 0) <= RARE * self.N for t in ids])
            return H[m].mean(0) if m.any() else H.mean(0)
        w = np.array([self._idf_t(t) for t in ids], dtype=np.float32) + 1e-3
        return (w[:, None] * H).sum(0) / w.sum()

    def _build(self):
        self.N = len(self.ids)
        self.df_t, self.df_w = Counter(), Counter()
        for ids, ws in zip(self.ids, self.words):
            self.df_t.update(set(ids))
            self.df_w.update(ws)
        if self.name == 'lamp':
            self.V = np.stack(self.LV)
        elif self.name in ('mean', 'last', 'idfmean', 'raremean'):
            P = np.stack([self._pool(i, h) for i, h in zip(self.ids, self.H)])
            self.c = np.zeros_like(P[0]) if self.name == 'mean' else P.mean(0)
            self.V = unit(P - self.c)
        elif self.name == 'maxsim':
            self.T = unit(np.concatenate(self.H) - self.mu)
            lens = [len(h) for h in self.H]
            self.starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)

    def _scores(self, text, state):
        if self.name == 'lamp':
            return self.V @ np.asarray(state, np.float32)
        ids, H = state
        if self.name in ('mean', 'last', 'idfmean', 'raremean'):
            return self.V @ unit(self._pool(ids, H.astype(np.float32)) - self.c)
        if self.name == 'maxsim':
            q = unit(H.astype(np.float32) - self.mu)
            best = np.maximum.reduceat(q @ self.T.T, self.starts, axis=1)          # [question tokens, entries]
            w = np.array([self._idf_t(t) for t in ids], dtype=np.float32) + 1e-3
            return (w[:, None] * best).sum(0) / w.sum()
        qw = set(WORD.findall(text.lower()))
        wt = {w: self._idf_w(w) for w in qw}
        tot = sum(wt.values()) or 1.0
        soft = np.array([sum(v for w, v in wt.items() if w in ew) / tot for ew in self.words], dtype=np.float32)
        if self.name == 'text':
            return soft
        rare = {w for w in qw if self.df_w.get(w, 0) <= RARE * self.N}
        return np.array([len(rare & ew) for ew in self.words], dtype=np.float32) + 0.01 * soft


def about(entry, item):
    """the stored entry is about this item: from its stretch, and its text holds the colour and the object word."""
    t = entry['text'].lower()
    return (entry['stretch'] == item['stretch'] and re.search(r'\b' + item['col'] + r'\b', t) is not None
            and re.search(r'\b' + item['obj'] + r's?\b', t) is not None)


def pick_cut(rows):
    """rows: dicts with form, top, ok (reworded/same: the top entry is about the item). The cut that maximises the mean
    of the three rates; ties -> the middle of the tied cuts."""
    cands = sorted({r['top'] for r in rows}) + [float('inf')]

    def rates(c):
        rw = [r['top'] >= c and r['ok'] for r in rows if r['form'] == 'changed']
        sm = [r['top'] >= c and r['ok'] for r in rows if r['form'] == 'same']
        nv = [r['top'] < c for r in rows if r['form'] == 'never']
        return (np.mean(rw) + np.mean(sm) + np.mean(nv)) / 3
    vals = [rates(c) for c in cands]
    best = max(vals)
    i = vals.index(best)                       # the first run of tied cuts: every value in (cands[i-1], cands[j]] decides alike
    j = i
    while j + 1 < len(cands) and vals[j + 1] >= best - 1e-12:
        j += 1
    lo = cands[i - 1] if i > 0 else cands[i] - 1e-3
    hi = cands[j] if cands[j] != float('inf') else cands[j - 1] + 1e-3 if j > 0 else 1.0
    return (lo + hi) / 2, best


def count(rows, cut):
    return dict(changed_right=sum(r['top'] >= cut and r['ok'] for r in rows if r['form'] == 'changed'),
                same_right=sum(r['top'] >= cut and r['ok'] for r in rows if r['form'] == 'same'),
                never_nothing=sum(r['top'] < cut for r in rows if r['form'] == 'never'),
                never_top_is_never_lesson=sum(r['top'] >= cut and r['top_kind'] == 'never_told' for r in rows if r['form'] == 'never'))


def main():
    import argparse
    import fcntl
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='lossless_full_s1122_store')
    ap.add_argument('--seed', type=int, default=1122)
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import lossless as LS
    CN = LS.CN
    d = os.path.join(CN.RUNS, a.run)
    entries = [json.loads(l) for l in open(os.path.join(d, 'store.jsonl')) if l.strip()]
    items, never = LS.make_plan(a.seed)
    qs = LS.question_list(items, never)
    by = {x['id']: x for x in items}
    mu = np.load(os.path.join(CN.IVOUT, 'centre_vec.npy'))
    with open(LS.LOCK, 'w') as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        tb = CN.Body()
        est = token_states(tb, [e['text'] for e in entries])
        qst = token_states(tb, [q['text'] for q in qs])
    half = lambda q: (1 if q['stretch'] in (1, 2) else 2) if q['form'] != 'never' else (1 if q['id'] < 104 else 2)  # noqa: E731
    table = {}
    for name in KEYS:
        k = Key(name, mu)
        k.add([e['text'] for e in entries], est)
        rows = []
        for q, s in zip(qs, qst):
            sc = k.scores(q['text'], s)
            j = int(np.argmax(sc))
            rows.append(dict(form=q['form'], id=q['id'], half=half(q), top=float(sc[j]), top_text=entries[j]['text'][:100],
                             top_stretch=entries[j]['stretch'], top_kind=entries[j]['kind'],
                             ok=q['form'] != 'never' and about(entries[j], by[q['id']])))
        h1, h2 = [r for r in rows if r['half'] == 1], [r for r in rows if r['half'] == 2]
        c1, _ = pick_cut(h1)
        c2, _ = pick_cut(h2)
        n2, n1 = count(h2, c1), count(h1, c2)                  # held-out: the cut from one half counted on the other
        held = {x: n1[x] + n2[x] for x in n1}
        cut_all, _ = pick_cut(rows)
        table[name] = dict(held_out=held, cut_half1=round(c1, 4), cut_half2=round(c2, 4), cut_all=round(cut_all, 4),
                           at_cut_all=count(rows, cut_all), top_right_no_cut=dict(
                               changed=sum(r['ok'] for r in rows if r['form'] == 'changed'),
                               same=sum(r['ok'] for r in rows if r['form'] == 'same')),
                           rows=rows)
        print(f"{name:8s} held-out: reworded right {held['changed_right']:2d}/24, same right {held['same_right']:2d}/24, "
              f"never-told nothing {held['never_nothing']}/8 (top = a never-told lesson {held['never_top_is_never_lesson']}) | "
              f"cuts {c1:.3f} / {c2:.3f}; on all {cut_all:.3f} | right item with no cut: reworded "
              f"{table[name]['top_right_no_cut']['changed']}/24, same {table[name]['top_right_no_cut']['same']}/24", flush=True)
    ok = [n for n in KEYS if table[n]['held_out']['never_nothing'] >= 6]
    order = sorted(ok, key=lambda n: (-table[n]['held_out']['changed_right'], -table[n]['held_out']['same_right'], KEYS.index(n)))
    pick = dict(key=order[0], cut=table[order[0]]['cut_all'], seed=a.seed, run=a.run, eligible=ok) if order else dict(key=None, eligible=[])
    json.dump(dict(table=table, pick=pick, entries=len(entries)), open(os.path.join(here, f'keys_table_s{a.seed}.json'), 'w'), indent=1)
    if order:
        json.dump(pick, open(os.path.join(here, f'watcher_pick_s{a.seed}.json'), 'w'), indent=1)
    print('PICK:', pick)


if __name__ == '__main__':
    main()
