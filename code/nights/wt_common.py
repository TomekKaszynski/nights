"""THE TABLE AT EVERY WORD: shared parts.

The test bed (items, stream, prompts, the answer reader, decoding settings) is the inner-voice build's, READ ONLY from
../inner_voice/out/ ; the functions marked COPIED are copied verbatim from ../inner_voice/iv_common.py (sha256 f6226b11...)
so that A, F and T see exactly the same prompts and are scored by exactly the same reader. Nothing is imported from
there (an import would write __pycache__ into inner_voice/).
"""
import hashlib
import json
import math
import os
import re
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# release: NIGHTS_DATA = the data root (a copy of the release's data/nights); IV_OUT = where prep.py wrote items.json
DATA = os.environ.get('NIGHTS_DATA', os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'nights'))
OUT = os.path.join(DATA, 'out')
IV_OUT = os.environ.get('IV_OUT', os.path.join(DATA, 'iv_out'))


def _dev():
    """release: the lab ran on 'mps' (Apple GPU) and, for the long nights, on 'cuda'. NIGHTS_DEVICE overrides."""
    d = os.environ.get('NIGHTS_DEVICE')
    if d:
        return d
    import torch
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


DEV = _dev()
MODEL = 'Qwen/Qwen3-0.6B'
MAX_NEW = 80                       # COPIED setting
INSTR = 'Give only the final answer.'   # COPIED setting
# the sibling's stage 0 AMENDMENT 2 (01:45): `prep.py 100 40`, 2,080 events (was 27f1511e…3820, 4,718 events)
STREAM_SHA = '9cffc9cde6ee87353deadb35a1ade84302a40a15118bb86e6cc9c8af4e1d3c77'
SEED = 1120
_tok = _model = None


# ---------------------------------------------------------------- the test bed (read only)
ITEMS_SHA = '273203eb591c77dbafdd098174fb65bb1b9781b0b3b421ecb07a94f0e7771fe0'   # amendment 2 (roles only changed; was 500f6c5e…)


def load_items():
    p = os.path.join(IV_OUT, 'items.json')
    h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    assert h == ITEMS_SHA, ('items.json changed: stop and report', h)
    d = json.load(open(p))
    return {it['id']: it for it in d['items']}, d['prompts']


def load_stream():
    ev = json.load(open(os.path.join(IV_OUT, 'stream.json')))
    h = hashlib.sha256(json.dumps(ev, sort_keys=True).encode()).hexdigest()
    assert h == STREAM_SHA, ('stream changed', h)
    return ev


def dev_stream(items):
    """The sibling fixes the dev FAMILIES but no dev ORDER (its dev use is not a stream). Mine, fixed here:
    every dev item, sorted by id, shuffled with random.Random(1120)."""
    import random
    ids = sorted(i for i, it in items.items() if it['role'] == 'dev')
    random.Random(SEED).shuffle(ids)
    return [dict(t=t, id=i, role='dev') for t, i in enumerate(ids)]


def model(dtype='fp32'):
    global _tok, _model
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MODEL)
        dt = {'bf16': torch.bfloat16, 'fp32': torch.float32, 'fp16': torch.float16}[dtype]
        _model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dt).to(DEV).eval()
    return _tok, _model


# ---------------------------------------------------------------- prompts (COPIED)
def qa(q, a):
    return f'Q: {q}\nA: {a}'


def user_text(arm, item, prompts=None):
    """COPIED (A and F only). T / TG use A's text exactly: nothing is added to her prompt."""
    q = item['input']
    if arm in ('A', 'T', 'TG', 'TE'):
        return f'Q: {q}\n\n{INSTR}'
    if arm == 'F':
        desc, exs = prompts[item['fam']]
        body = '\n\n'.join(qa(x, a) for x, a in exs)
        return f'{desc}\n\n{body}\n\nQ: {q}\n\n{INSTR}'
    if arm == 'bare':
        return f'Q: {q}'
    raise ValueError(arm)


def chat(tok, text):
    return tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


# ---------------------------------------------------------------- the answer reader (COPIED verbatim)
NUMW = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen '
                                    'fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}


def options(inp):
    return dict(re.findall(r'^\(([A-R])\)\s*(.+?)\s*$', inp, flags=re.M))


def extract(out, item):
    s = out.strip()
    m = list(re.finditer(r'answer is[:\s]*', s, flags=re.I))
    if m:
        s = s[m[-1].end():].strip()
    typ = item['type']
    if typ == 'mc':
        m = re.search(r'\(([A-R])\)', s)
        if m:
            return f'({m.group(1)})'
        m = re.match(r'^\s*\**([A-R])(?:[).:,\s*]|$)', s)
        if m:
            return f'({m.group(1)})'
        hits = [k for k, v in options(item['input']).items() if v.lower() in s.lower()]
        return f'({hits[0]})' if len(hits) == 1 else None
    if typ == 'bin':
        labs = {'True', 'False'} if item['fam'] == 'boolean_expressions' else (
            {'valid', 'invalid'} if item['fam'] == 'formal_fallacies' else {'Yes', 'No'})
        if item['fam'] == 'sports_understanding':
            labs = {'yes', 'no'}
        low = {l.lower(): l for l in labs}
        m = re.search(r'\b(' + '|'.join(sorted(low, key=len, reverse=True)) + r')\b', s.lower())
        return low[m.group(1)] if m else None
    if typ == 'num':
        low = s.lower()
        for w, v in NUMW.items():
            low = re.sub(r'\b' + w + r'\b', str(v), low)
        nums = re.findall(r'-?\d+', low.replace(',', ''))
        return nums[-1] if nums else None
    if typ == 'words':
        lst = item['input'].split('List:', 1)[1].split()
        keep = set(w.lower() for w in lst)
        toks = [t for t in re.findall(r"[a-z0-9&'\-]+", s.lower()) if t in keep]
        return ' '.join(toks) if toks else None
    if typ == 'dyck':
        line = s.split('\n')[0]
        cl = ''.join(c for c in line if c in ')]}>')
        return ' '.join(cl) if cl else None
    raise ValueError(typ)


def is_right(pred, item):
    if pred is None:
        return False
    t = item['target']
    if item['type'] == 'words':
        return pred.split() == t.lower().split()
    if item['type'] == 'dyck':
        return pred.replace(' ', '') == t.replace(' ', '')
    return pred.strip() == t.strip()


# ---------------------------------------------------------------- her state at a word (the table's keys)
def key_module(mdl, spec):
    """spec 'res<L>' = the residual stream leaving block L (0-based); 'ffn<L>' = the normed input of block L's
    feed-forward part (what the 2020 nearest-neighbour LM used, at the last block); 'final' = the normed state the
    output layer reads."""
    if spec == 'final':
        return mdl.model.norm
    if spec.startswith('res'):
        return mdl.model.layers[int(spec[3:])]
    if spec.startswith('ffn'):
        return mdl.model.layers[int(spec[3:])].post_attention_layernorm
    raise ValueError(spec)


class Capture:
    """Forward hooks that keep the output of the chosen modules (all positions of the last call)."""

    def __init__(self, mdl, specs):
        self.out, self.h = {}, []
        for s in specs:
            self.h.append(key_module(mdl, s).register_forward_hook(self._mk(s)))

    def _mk(self, s):
        def f(mod, inp, out):
            self.out[s] = out[0] if isinstance(out, tuple) else out
        return f

    def remove(self):
        for h in self.h:
            h.remove()


def lived_ids(tok, item):
    """What she lived for one item: A's prompt, then the right answer, then the end-of-turn mark (so the table can
    also teach her where to stop). Prompt and answer are tokenized apart: the answer's tokens are the ones she would
    write herself after the prompt."""
    p = tok(chat(tok, user_text('A', item)), add_special_tokens=False)['input_ids']
    a = tok(item['target'], add_special_tokens=False)['input_ids'] + [tok.convert_tokens_to_ids('<|im_end|>')]
    return p, a


# ---------------------------------------------------------------- the table (keys on disk, searched on MPS)
class Table:
    """Pairs (her state at a position -> the token that came next), in the order she lived them.
    owner[j] = stream position t of the item the pair came from; the table seen at event t is the prefix of pairs
    whose owner < t (pairs are appended in stream order, so it is a prefix: cut[t])."""

    def __init__(self, keys, vals, owner, is_ans, device=DEV):
        import torch
        self.keys = torch.as_tensor(keys).to(device)            # [N, d] (float16 or float32)
        self.k2 = (self.keys.float() ** 2).sum(1)                # [N]
        self.vals = torch.as_tensor(vals.astype(np.int64)).to(device)
        self.owner = np.asarray(owner)
        self.is_ans = np.asarray(is_ans, dtype=bool)
        self.n = len(vals)

    def cut_before(self, t):
        """Number of pairs whose owner < t."""
        return int(np.searchsorted(self.owner, t, side='left'))

    def search(self, q, cuts, k):
        """q [B, d] float32 on MPS, cuts [B] ints. Returns (d2 [B, k] squared distances, idx [B, k]); entries
        beyond a row's cut are +inf / -1."""
        import torch
        B = q.shape[0]
        kk = max(1, min(k, self.n))
        out_d = torch.full((B, kk), float('inf'), device=q.device)
        out_i = torch.full((B, kk), -1, dtype=torch.long, device=q.device)
        if self.n == 0:
            return out_d, out_i
        CH = 200_000
        q2 = (q.float() ** 2).sum(1, keepdim=True)
        cuts_t = torch.as_tensor(cuts, device=q.device).view(-1, 1)
        for s in range(0, self.n, CH):
            e = min(self.n, s + CH)
            if s >= max(cuts):
                break
            kc = self.keys[s:e].float()
            d2 = q2 - 2.0 * (q.float() @ kc.T) + self.k2[s:e].view(1, -1)
            pos = torch.arange(s, e, device=q.device).view(1, -1)
            d2 = torch.where(pos < cuts_t, d2.clamp(min=0.0), torch.full_like(d2, float('inf')))
            cat_d = torch.cat([out_d, d2], 1)
            cat_i = torch.cat([out_i, pos.expand(B, -1)], 1)
            m = min(kk, cat_d.shape[1])
            vd, vi = torch.topk(cat_d, m, dim=1, largest=False)
            out_d, out_i = vd, torch.gather(cat_i, 1, vi)
        out_i = torch.where(torch.isinf(out_d), torch.full_like(out_i, -1), out_i)
        return out_d, out_i


def knn_dist(table, d2, idx, temp, vocab):
    """The table's next-token distribution: neighbours weighted by exp(-d2 / temp), normalised. Rows with no
    neighbour get all zeros (and a flag)."""
    import torch
    B = d2.shape[0]
    logits = -d2 / temp
    w = torch.softmax(logits, dim=1)
    w = torch.where(torch.isinf(d2), torch.zeros_like(w), w)
    w = torch.nan_to_num(w, nan=0.0)
    vals = table.vals[idx.clamp(min=0)]
    p = torch.zeros(B, vocab, device=d2.device)
    p.scatter_add_(1, vals, w)
    has = (~torch.isinf(d2[:, 0]))
    return p, has


GATE_FEATS = ('d1', 'dmean', 'knn_top', 'lm_top', 'lm_ent')


def gate_features(d2, p_knn, logp_lm, scale):
    """Per row: nearest distance and mean top-k distance (divided by the layer's dev scale), the table's top
    probability, her own top probability and her entropy."""
    import torch
    fin = ~torch.isinf(d2)
    d1 = torch.where(fin[:, 0], d2[:, 0], torch.full_like(d2[:, 0], 1e4 * scale)) / scale
    dm = torch.where(fin, d2, torch.zeros_like(d2)).sum(1) / fin.sum(1).clamp(min=1) / scale
    dm = torch.where(fin[:, 0], dm, torch.full_like(dm, 1e4))
    tv = torch.topk(logp_lm, 50, dim=1).values          # her top 50 words (the same in fitting and in decoding)
    pt = tv.exp()
    return torch.stack([torch.log1p(d1), torch.log1p(dm), p_knn.max(1).values, pt[:, 0],
                        -(pt * tv.clamp(min=-80)).sum(1)], 1)


def mix(logp_lm, p_knn, has, lam):
    """lam: float or [B] tensor. Rows without any neighbour keep her own distribution."""
    import torch
    lam = torch.as_tensor(lam, device=logp_lm.device, dtype=torch.float32)
    if lam.dim() == 0:
        lam = lam.expand(logp_lm.shape[0])
    lam = torch.where(has, lam, torch.zeros_like(lam)).view(-1, 1)
    p = (1 - lam) * logp_lm.exp() + lam * p_knn
    return torch.log(p.clamp(min=1e-30))


# ---------------------------------------------------------------- batched greedy generation (COPIED, plus the table)
def generate(texts, cuts=None, table=None, spec=None, k=0, temp=1.0, lam=0.0, gate=None, scale=1.0,
             bs_tokens=24000, max_bs=32, log=None, trace=None):
    """Greedy, as the sibling's iv_common.generate (same batching rule, left padding, MAX_NEW, eos set).
    With a table: at every position where she writes, her state (hook on `spec`) is looked up among the pairs
    before that row's cut, and the table's distribution is mixed into hers with weight `lam` (or gate(features)).
    Returns list of (text, n tokens written, seconds of its batch / batch size, n look-ups)."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList
    tok, mdl = model()
    tok.padding_side = 'left'
    enc = [tok(t, add_special_tokens=False)['input_ids'] for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(enc[i]))
    res = [None] * len(texts)
    i = 0
    eos = {tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id, tok.pad_token_id}
    cap = Capture(mdl, [spec]) if table is not None else None
    stats = dict(lookups=0)

    class Mixer(LogitsProcessor):
        def __init__(self, rows_cut, row_ids):
            self.cut = rows_cut
            self.row_ids = row_ids

        def __call__(self, input_ids, scores):
            logp = torch.log_softmax(scores.float(), dim=-1)
            if max(self.cut) <= 0:
                return logp
            q = cap.out[spec][:, -1, :].float()
            d2, idx = table.search(q, self.cut, k)
            p_knn, has = knn_dist(table, d2, idx, temp, logp.shape[1])
            stats['lookups'] += int(has.sum())
            if gate is not None:
                lam_r = gate(gate_features(d2, p_knn, logp, scale))
            else:
                lam_r = lam
            out = mix(logp, p_knn, has, lam_r)
            if trace is not None:
                trace.append(dict(rows=self.row_ids, d1=d2[:, 0].tolist(),
                                  lam=(lam_r.tolist() if torch.is_tensor(lam_r) else lam_r)))
            return out

    try:
        while i < len(order):
            L = len(enc[order[min(i + max_bs, len(order)) - 1]]) + MAX_NEW
            bs = max(1, min(max_bs, bs_tokens // L))
            idx = order[i:i + bs]
            i += bs
            ml = max(len(enc[j]) for j in idx)
            ids = torch.full((len(idx), ml), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), ml), dtype=torch.long)
            for r, j in enumerate(idx):
                ids[r, ml - len(enc[j]):] = torch.tensor(enc[j])
                att[r, ml - len(enc[j]):] = 1
            procs = None
            if table is not None:
                procs = LogitsProcessorList([Mixer([cuts[j] for j in idx], idx)])
            t0 = time.time()
            with torch.no_grad():
                g = mdl.generate(input_ids=ids.to(DEV), attention_mask=att.to(DEV), max_new_tokens=MAX_NEW,
                                 do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id, eos_token_id=list(eos), logits_processor=procs)
            dt = time.time() - t0
            g = g[:, ml:].cpu().tolist()
            for r, j in enumerate(idx):
                seq = g[r]
                n = 0
                for x in seq:
                    if x in eos:
                        break
                    n += 1
                res[j] = (tok.decode(seq[:n], skip_special_tokens=True), n, dt / len(idx))
            if log:
                log(i, len(order))
    finally:
        if cap is not None:
            cap.remove()
    return res


# ---------------------------------------------------------------- misc
def save_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, name + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    os.replace(tmp, os.path.join(OUT, name))


def load_json(name):
    return json.load(open(os.path.join(OUT, name)))


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S %Z')


# ================================================================ THE CHAIN-OF-THOUGHT FORMAT (the sibling's, from 04:00)
# COPIED VERBATIM from ../inner_voice/iv_common.py (its amendments 1 / 1a): the CoT instruction, the A prompt, the
# 1-shot F prompt and the CoT answer reader. My T / TG use A's prompt exactly.
INSTR_COT = ("Think step by step. Finish by writing 'So the answer is' followed by your final answer "
             "(for a multiple-choice question, the option letter in brackets; for a yes / no question, Yes or No).")
COT_CAP = 320


def user_cot_A(item):
    return f"Q: {item['input']}\n\n{INSTR_COT}"


def extract_cot(out, item):
    """COPIED: the sibling's extract(out, item, cot=True)."""
    s = out.strip()
    m = re.search(r'(?:^|\n)\s*Q:', s)
    if m and m.start() > 0:
        s = s[:m.start()].strip()
    whole = s
    m = list(re.finditer(r'answer is[:\s*]*', s, flags=re.I))
    found = bool(m)
    if m:
        s = s[m[-1].end():].strip()
        s = s.split('\n')[0]
    else:
        lines = [l for l in s.split('\n') if l.strip()]
        s = lines[-1] if lines else ''
    last = not found
    p = _read_cot(s, item, last, True, found)
    if p is None and found:
        p = _read_cot(whole, item, True, True, False)
    return p


def _read_cot(s, item, last, cot, found):
    """COPIED: the sibling's _read."""
    typ = item['type']
    if typ == 'mc':
        ms = re.findall(r'\(([A-R])\)', s)
        if ms:
            return f'({ms[-1] if last else ms[0]})'
        m = re.match(r'^\s*\**([A-R])(?:[).:,\s*]|$)', s)
        if m:
            return f'({m.group(1)})'
        hits = [k for k, v in options(item['input']).items() if v.lower() in s.lower()]
        return f'({hits[0]})' if len(hits) == 1 else None
    if typ == 'bin':
        labs = {'True', 'False'} if item['fam'] == 'boolean_expressions' else (
            {'valid', 'invalid'} if item['fam'] == 'formal_fallacies' else {'Yes', 'No'})
        if item['fam'] == 'sports_understanding':
            labs = {'yes', 'no'}
        low = {l.lower(): l for l in labs}
        ms = re.findall(r'\b(' + '|'.join(sorted(low, key=len, reverse=True)) + r')\b', s.lower())
        return low[ms[-1] if last else ms[0]] if ms else None
    if typ == 'num':
        low = s.lower()
        for w, v in NUMW.items():
            low = re.sub(r'\b' + w + r'\b', str(v), low)
        nums = re.findall(r'-?\d+', low.replace(',', ''))
        if not nums:
            return None
        return nums[0] if (cot and found) else nums[-1]
    if typ == 'words':
        lst = item['input'].split('List:', 1)[1].split()
        keep = set(w.lower() for w in lst)
        toks = [t for t in re.findall(r"[a-z0-9&'\-]+", s.lower()) if t in keep]
        return ' '.join(toks) if toks else None
    if typ == 'dyck':
        line = s.split('\n')[0]
        cl = ''.join(c for c in line if c in ')]}>')
        return ' '.join(cl) if cl else None
    raise ValueError(typ)


# ---------------------------------------------------------------- her answer line (mine)
def cut_at_q(out):
    """The sibling's reader first cuts her text at the first 'Q:' line she writes herself."""
    s = out.strip()
    m = re.search(r'(?:^|\n)\s*Q:', s)
    return s[:m.start()].strip() if (m and m.start() > 0) else s


def slot_prefix(out):
    """Her own text up to and including her LAST 'answer is' (where the reader reads her answer), or None."""
    s = cut_at_q(out)
    m = list(re.finditer(r'answer is', s, flags=re.I))
    if not m:
        return None
    return s[:m[-1].end()]


def lived_ids_cot(tok, item, her_out):
    """What she lived in the CoT format: A's prompt + her own text up to her last 'answer is' + ' ' + the RIGHT answer
    + end-of-turn (no 'answer is' in her text: her whole text + '\\nSo the answer is ' + right answer + end).
    Returns (prompt ids, her ids up to the answer line, answer-line ids incl. the end mark)."""
    p = tok(chat(tok, user_cot_A(item)), add_special_tokens=False)['input_ids']
    pre = slot_prefix(her_out)
    if pre is None:
        pre = cut_at_q(her_out) + '\nSo the answer is'
    h = tok(pre, add_special_tokens=False)['input_ids']
    a = tok(' ' + item['target'], add_special_tokens=False)['input_ids'] + [tok.convert_tokens_to_ids('<|im_end|>')]
    return p, h, a


_NL = None


def newline_ids(tok):
    global _NL
    if _NL is None:
        _NL = set(i for i in range(len(tok)) if '\n' in tok.decode([i]))
    return _NL


def generate_ids(seqs, cuts=None, table=None, spec=None, k=0, temp=1.0, lam=0.0, gate=None, scale=1.0,
                 max_new=80, bs_tokens=24000, max_bs=32, stop_newline=True, trace=None):
    """Greedy continuation of pre-tokenized sequences (her text up to her last 'answer is'), bfloat16 as the sibling's
    A, left padding, batches of at most 32 / 24,000 tokens; stops at the end mark or (stop_newline) at the end of the
    line. The table is mixed in at every written word exactly as in `generate`. Returns (text, n words, sec / item)."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
    tok, mdl = model('bf16')
    eos = {tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id, tok.pad_token_id}
    nl = torch.tensor(sorted(newline_ids(tok)), device=DEV)
    SKIP = ': \t\n\r*'
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    res = [None] * len(seqs)
    cap = Capture(mdl, [spec]) if table is not None else None

    class Mixer(LogitsProcessor):
        def __init__(self, rows_cut, row_ids):
            self.cut, self.row_ids = rows_cut, row_ids

        def __call__(self, input_ids, scores):
            logp = torch.log_softmax(scores.float(), dim=-1)
            if max(self.cut) <= 0:
                return logp
            q = cap.out[spec][:, -1, :].float()
            d2, idx = table.search(q, self.cut, k)
            p_knn, has = knn_dist(table, d2, idx, temp, logp.shape[1])
            lam_r = gate(gate_features(d2, p_knn, logp, scale)) if gate is not None else lam
            if trace is not None:
                trace.append(dict(rows=self.row_ids, lam=(lam_r.tolist() if torch.is_tensor(lam_r) else lam_r)))
            return mix(logp, p_knn, has, lam_r)

    class StopNL(StoppingCriteria):
        """Stop a row at the end of its answer line, read as the sibling's reader reads it: the ':', spaces,
        newlines and '*' right after 'answer is' are skipped; the line ends at the first newline AFTER that."""
        start = 0

        def __call__(self, input_ids, scores, **kw):
            B = input_ids.shape[0]
            if not stop_newline:
                return torch.zeros(B, dtype=torch.bool, device=input_ids.device)
            last_nl = torch.isin(input_ids[:, -1], nl).cpu().tolist()
            out = []
            for r in range(B):
                if not last_nl[r]:
                    out.append(False)
                    continue
                txt = tok.decode(input_ids[r, self.start:].tolist(), skip_special_tokens=True)
                out.append('\n' in txt.lstrip(SKIP))
            return torch.tensor(out, dtype=torch.bool, device=input_ids.device)

    i = 0
    try:
        while i < len(order):
            L = len(seqs[order[min(i + max_bs, len(order)) - 1]]) + max_new
            bs = max(1, min(max_bs, bs_tokens // L))
            idx = order[i:i + bs]
            i += bs
            ml = max(len(seqs[j]) for j in idx)
            ids = torch.full((len(idx), ml), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), ml), dtype=torch.long)
            for r, j in enumerate(idx):
                ids[r, ml - len(seqs[j]):] = torch.tensor(seqs[j])
                att[r, ml - len(seqs[j]):] = 1
            procs = LogitsProcessorList([Mixer([cuts[j] for j in idx], idx)]) if table is not None else None
            stopper = StopNL()
            stopper.start = ml
            t0 = time.time()
            with torch.no_grad():
                g = mdl.generate(input_ids=ids.to(DEV), attention_mask=att.to(DEV), max_new_tokens=max_new,
                                 do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id, eos_token_id=list(eos), logits_processor=procs,
                                 stopping_criteria=StoppingCriteriaList([stopper]))
            dt = time.time() - t0
            g = g[:, ml:].cpu().tolist()
            for r, j in enumerate(idx):
                n = 0
                for x in g[r]:
                    if x in eos:
                        break
                    n += 1
                txt = tok.decode(g[r][:n], skip_special_tokens=True)
                if stop_newline:     # the answer line, cut as the reader cuts it
                    lead = len(txt) - len(txt.lstrip(SKIP))
                    e = txt.find('\n', lead)
                    if e >= 0:
                        txt = txt[:e + 1]
                res[j] = (txt, n, dt / len(idx))
    finally:
        if cap is not None:
            cap.remove()
    return res


SIB_COPY = os.path.join(OUT, 'sibling_copies', 'cot')


def sib_file(fname):
    """The sibling's per-item files are used ONLY from my hashed copies (out/sibling_copies/cot/SHA256.txt)."""
    p = os.path.join(SIB_COPY, fname)
    assert os.path.exists(p), ('copy the sibling file first (with its hash)', fname)
    return p


def dev_stream_cot(items):
    """Dev in the CoT format: the sibling's 500 dev CoT A items (100 a dev family, its seeded subset), in MY dev order
    (dev_stream), renumbered t = 0..499."""
    have = {r['id'] for r in read_jsonl(sib_file('dev_cot_A.jsonl'))}
    ids = [e['id'] for e in dev_stream(items) if e['id'] in have]
    return [dict(t=t, id=i, role='dev') for t, i in enumerate(ids)]
