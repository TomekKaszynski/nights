"""THE INNER VOICE: shared parts. Model, prompts, the answer reader, batched generation, embeddings,
the hand-written LoRA. See FROZEN_CHOICES.md."""
import json
import math
import os
import re
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('IV_OUT', os.path.join(HERE, 'out'))  # the box sets one OUT per body
MODEL = os.environ.get('IV_MODEL', 'Qwen/Qwen3-0.6B')  # the body-size row sets Qwen/Qwen3-1.7B
K_SHOW = 3
TOP_N = 5
MAX_NEW = 80
INSTR = 'Give only the final answer.'
VOICE = '(Inner voice: this is like what I met before; there, this was right.)'

_tok = _model = None


def load_items():
    d = json.load(open(os.path.join(OUT, 'items.json')))
    return {it['id']: it for it in d['items']}, d['prompts']


def load_stream():
    return json.load(open(os.path.join(OUT, 'stream.json')))


def model(dtype='bf16'):
    global _tok, _model
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(MODEL)
        dt = {'bf16': torch.bfloat16, 'fp32': torch.float32, 'fp16': torch.float16}[dtype]
        _model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dt).to(device()).eval()
    return _tok, _model


def device():
    """IV_DEVICE if set, else CUDA when present, else MPS (this Mac), else CPU."""
    import torch
    d = os.environ.get('IV_DEVICE')
    if d:
        return d
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


# ---------------------------------------------------------------- prompts
def qa(q, a):
    return f'Q: {q}\nA: {a}'


def user_text(arm, item, shown=None, prompts=None):
    """STAGE 1a (answer-only). arm A/E: plain; bare/Ebare: no instruction; F: the set's own 3 examples;
    B/C/D: inner voice."""
    q = item['input']
    if arm in ('bare', 'Ebare'):
        return f'Q: {q}'
    if arm in ('A', 'E') or (arm in ('B', 'C', 'D') and not shown):
        return f'Q: {q}\n\n{INSTR}'
    if arm == 'F':
        desc, exs = prompts[item['fam']]
        body = '\n\n'.join(qa(x, a) for x, a in exs)
        return f'{desc}\n\n{body}\n\nQ: {q}\n\n{INSTR}'
    body = '\n\n'.join(qa(s['input'], s['target']) for s in shown)
    return f'{VOICE}\n\n{body}\n\nQ: {q}\n\n{INSTR}'


# ---------------------------------------------------------------- STAGE 1b on: chain of thought
INSTR_COT = ("Think step by step. Finish by writing 'So the answer is' followed by your final answer "
             "(for a multiple-choice question, the option letter in brackets; for a yes / no question, Yes or No).")
_cot_prompts = None


def cot_prompts():
    """BBH's own 3-shot CoT exemplars (canary header stripped): fam -> (description, [(q, full A text)])."""
    global _cot_prompts
    if _cot_prompts is None:
        d = os.path.join(os.environ.get('BBH_DIR', os.path.join(HERE, 'data', 'bbh')), 'cot-prompts')
        _cot_prompts = {}
        for f in os.listdir(d):
            txt = open(os.path.join(d, f), encoding='utf-8').read()
            if '-----' in txt:
                txt = txt.split('-----', 1)[1]
            blocks = re.split(r'\n\n(?=Q: )', txt.strip('\n'))
            exs = []
            for b in blocks[1:]:
                q, a = b[3:].split('\nA: ', 1)
                exs.append((q.strip(), a.strip()))
            _cot_prompts[f[:-4]] = (blocks[0].strip(), exs)
    return _cot_prompts


def strip_final(text):
    """Her worked answer without its final answer: cut at the LAST 'So the answer is' / 'the answer is' / 'final answer'."""
    t = text.strip()
    pat = r'(\*\*)?(so,?\s+)?(the\s+)?(final\s+)?answer\s+is'
    m = list(re.finditer(pat, t, flags=re.I))
    if m:
        t = t[:m[-1].start()].rstrip(' \n*:-')
        while True:  # 'So the answer is:\n\nSo the answer is X.' -> cut the empty lead-in too
            m = list(re.finditer(pat, t, flags=re.I))
            if m and '\n' not in t[m[-1].end():].strip(' \n*:-'):  # a final-answer phrase on the last line
                t = t[:m[-1].start()].rstrip(' \n*:-')
            else:
                break
    return t.rstrip(' \n*:-')


def render(s, style):
    """One stored item as the voice shows it. s: input, target, out (her own text), right (bool).
    style 'mix': right -> her own text; wrong -> the bare right answer.
    'wrongfix': right -> her own text; wrong -> her text + the check's correction."""
    if s['right']:
        if style == 'steps':  # coordinator form (i): her steps WITHOUT the final answer line
            return qa(s['input'], strip_final(s['out']))
        return qa(s['input'], s['out'].strip())
    if style == 'wrongfix':
        return qa(s['input'], s['out'].strip() + f"\n(Checked: wrong. The right answer is {s['target']}.)")
    return qa(s['input'], f"So the answer is {s['target']}.")


def user_cot(arm, item, shown=None, style='mix', nshot=1):
    """A/E: plain; F: BBH's standard CoT prompt (description + its first nshot worked exemplars);
    B/C/D/V*: the inner voice. Silent voice = A's text."""
    q = item['input']
    if arm in ('bare', 'Ebare'):
        return f'Q: {q}'
    if arm == 'F':
        desc, exs = cot_prompts()[item['fam']]
        exs = exs[:nshot]
        body = '\n\n'.join(qa(x, a) for x, a in exs)
        return f'{desc}\n\n{body}\n\nQ: {q}\n\n{INSTR_COT}'
    if not shown:
        return f'Q: {q}\n\n{INSTR_COT}'
    body = '\n\n'.join(render(s, style) for s in shown)
    return f'{VOICE}\n\n{body}\n\nQ: {q}\n\n{INSTR_COT}'


def chat(tok, text):
    return tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


# ---------------------------------------------------------------- the answer reader (same for every arm)
NUMW = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve thirteen '
                                    'fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split())}


def options(inp):
    return dict(re.findall(r'^\(([A-R])\)\s*(.+?)\s*$', inp, flags=re.M))


def extract(out, item, cot=False):
    """cot=True (stage 1b on): cut at the first 'Q:' line she writes herself; then the text after the LAST
    'answer is' (its first line, first match); if there is none, the last non-empty line (last match)."""
    s = out.strip()
    if cot:
        m = re.search(r'(?:^|\n)\s*Q:', s)
        if m and m.start() > 0:
            s = s[:m.start()].strip()
    whole = s
    m = list(re.finditer(r'answer is[:\s*]*', s, flags=re.I))
    found = bool(m)
    if m:
        s = s[m[-1].end():].strip()
        if cot:
            s = s.split('\n')[0]
    elif cot:
        lines = [l for l in s.split('\n') if l.strip()]
        s = lines[-1] if lines else ''
    last = cot and not found
    if cot:
        p = _read(s, item, last, cot, found)
        if p is None and found:  # nothing after the last 'answer is': the last answer anywhere in her text
            p = _read(whole, item, True, cot, False)
        return p
    return _read(s, item, last, cot, found)


def _read(s, item, last, cot, found):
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


def is_right(pred, item):
    if pred is None:
        return False
    t = item['target']
    if item['type'] == 'words':
        return pred.split() == t.lower().split()
    if item['type'] == 'dyck':
        return pred.replace(' ', '') == t.replace(' ', '')
    return pred.strip() == t.strip()


# ---------------------------------------------------------------- batched generation
def generate(texts, bs_tokens=24000, max_bs=32, log=None, max_new=None):
    """texts: list of chat-rendered prompts. Returns list of (output text, n tokens written). Greedy."""
    import torch
    tok, mdl = model()
    tok.padding_side = 'left'
    enc = [tok(t, add_special_tokens=False)['input_ids'] for t in texts]
    order = sorted(range(len(texts)), key=lambda i: len(enc[i]))
    res = [None] * len(texts)
    i = 0
    eos = {tok.convert_tokens_to_ids('<|im_end|>'), tok.eos_token_id, tok.pad_token_id}
    max_new = max_new or MAX_NEW
    seg = int(os.environ.get('IV_SEG', '0'))
    if seg > 0:
        return _generate_seg(tok, mdl, enc, eos, max_new, seg, bs_tokens, max_bs, log)
    while i < len(order):
        L = len(enc[order[min(i + max_bs, len(order)) - 1]]) + max_new
        bs = max(1, min(max_bs, bs_tokens // L))
        idx = order[i:i + bs]
        i += bs
        ml = max(len(enc[j]) for j in idx)
        ids = torch.full((len(idx), ml), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(idx), ml), dtype=torch.long)
        for r, j in enumerate(idx):
            ids[r, ml - len(enc[j]):] = torch.tensor(enc[j])
            att[r, ml - len(enc[j]):] = 1
        with torch.no_grad():
            g = mdl.generate(input_ids=ids.to(device()), attention_mask=att.to(device()), max_new_tokens=max_new,
                             do_sample=False, temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id, eos_token_id=list(eos))
        g = g[:, ml:].cpu().tolist()
        for r, j in enumerate(idx):
            seq = g[r]
            n = 0
            for x in seq:
                if x in eos:
                    break
                n += 1
            res[j] = (tok.decode(seq[:n], skip_special_tokens=True), n, n >= max_new)
        if log:
            log(i, len(order))
    return res


def _generate_seg(tok, mdl, enc, eos, max_new, seg, bs_tokens, max_bs, log=None):
    """Greedy generation in segments of `seg` new tokens: after each segment the finished answers leave the batch and
    waiting prompts take their places (shortest prompts first), so no batch waits on its longest answer for long.
    Each segment re-reads prompt + text so far (greedy: the same tokens as one long run, up to float rounding)."""
    import torch
    if device() == 'cuda':  # never ask for more KV cache than the card holds (keys + values, all layers, bf16)
        cfg = mdl.config
        hd = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
        per_tok = cfg.num_hidden_layers * cfg.num_key_value_heads * hd * 2 * 2
        free = torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        bs_tokens = max(4096, min(bs_tokens, int(0.6 * (free - 3 * 2 ** 30) / per_tok)))
    n = len(enc)
    gen = [[] for _ in range(n)]
    hit_eos = [False] * n
    pending = sorted(range(n), key=lambda i: len(enc[i]))
    active, done_n = [], 0
    while pending or active:
        while pending and len(active) < max_bs:
            cand = active + [pending[0]]
            L = max(len(enc[i]) + len(gen[i]) for i in cand) + seg
            if active and len(cand) * L > bs_tokens:
                break
            active.append(pending.pop(0))
        ml = max(len(enc[i]) + len(gen[i]) for i in active)
        ids = torch.full((len(active), ml), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(active), ml), dtype=torch.long)
        for r, i in enumerate(active):
            x = enc[i] + gen[i]
            ids[r, ml - len(x):] = torch.tensor(x)
            att[r, ml - len(x):] = 1
        steps = min(seg, max(max_new - len(gen[i]) for i in active))
        with torch.no_grad():
            g = mdl.generate(input_ids=ids.to(device()), attention_mask=att.to(device()), max_new_tokens=steps,
                             do_sample=False, temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.pad_token_id, eos_token_id=list(eos))
        g = g[:, ml:].cpu().tolist()
        still = []
        for r, i in enumerate(active):
            for x in g[r]:
                if x in eos:
                    hit_eos[i] = True
                    break
                if len(gen[i]) >= max_new:
                    break
                gen[i].append(x)
            if hit_eos[i] or len(gen[i]) >= max_new:
                done_n += 1
            else:
                still.append(i)
        active = still
        if log:
            log(done_n, n)
    return [(tok.decode(gen[i], skip_special_tokens=True), len(gen[i]), (not hit_eos[i]) and len(gen[i]) >= max_new)
            for i in range(n)]


# ---------------------------------------------------------------- embeddings (the watcher's pointer)
def embed(texts, layers=(14, -1), bs=8):
    """Mean of hidden states over the text's tokens, FIRST TOKEN DROPPED (it carries most of the norm).
    No template. Returns {layer: float32 array [n, d]}."""
    import torch
    tok, mdl = model()
    tok.padding_side = 'right'
    out = {l: [] for l in layers}
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], return_tensors='pt', padding=True, add_special_tokens=False)
        with torch.no_grad():
            h = mdl.model(input_ids=b['input_ids'].to(device()), attention_mask=b['attention_mask'].to(device()),
                          output_hidden_states=True).hidden_states  # the body only: no vocabulary logits
        m = b['attention_mask'].clone()
        m[:, 0] = 0
        m = m.to(device()).unsqueeze(-1).float()
        for l in layers:
            x = h[l].float()
            out[l].append(((x * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
    return {l: np.concatenate(v) for l, v in out.items()}


def save_json(name, obj):
    os.makedirs(OUT, exist_ok=True)
    tmp = os.path.join(OUT, name + '.tmp')
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    os.replace(tmp, os.path.join(OUT, name))


def pct(a, b):
    return round(100.0 * a / b, 1) if b else None


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S %Z')


def run_texts(fname, jobs, max_new=None, dtype='bf16', chunk=128, **kw):
    """jobs: list of (key, item, user_text). Resumable; appends one JSON line per job to out/<fname>."""
    max_new = max_new or int(os.environ.get('IV_CAP', '320'))  # the box sets IV_CAP=1024
    kw = {**kw, **({'bs_tokens': int(os.environ['IV_BS_TOKENS'])} if os.environ.get('IV_BS_TOKENS') else {}),
          **({'max_bs': int(os.environ['IV_MAX_BS'])} if os.environ.get('IV_MAX_BS') else {})}
    path = os.path.join(OUT, fname)
    done = set()
    if os.path.exists(path):
        done = {r['key'] for r in read_rows(fname)}
    todo = [j for j in jobs if j[0] not in done]
    if not todo:
        return
    tok, _ = model(dtype)
    chunk = int(os.environ.get('IV_CHUNK', chunk))
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        res = generate([chat(tok, t) for _, _, t in part], max_new=max_new, **kw)
        with open(path, 'a') as f:
            for (key, it, _), (o, n, cap) in zip(part, res):
                p = extract(o, it, cot=True)
                f.write(json.dumps(dict(key=key, id=it['id'], out=o, ntok=n, cap=cap, pred=p,
                                        right=is_right(p, it))) + '\n')
        print(fname, s + len(part), '/', len(todo), now(), flush=True)


def read_rows(fname):
    path = os.path.join(OUT, fname)
    rows = []
    if os.path.exists(path):
        for l in open(path):
            try:
                rows.append(json.loads(l))
            except json.JSONDecodeError:  # a line cut by a stop: that item is simply redone
                pass
    return rows
