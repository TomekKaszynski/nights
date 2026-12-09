"""THE CHAT WHOSE NIGHT FIRES BY ITSELF AT COMPACTION, ON Qwen3.5-0.8B (a COPY of the lab's chat_nights.py of 20 Nov 22:58,
md5 0d442f1e6cd9837391b0ffb89e7bf562, + the lab's 23:2x fix (compaction before the watcher looks) and the lab's 00:10 change (an exact repeat of a corrected thing answered from the disk; --no_exact for reads); with a `--body 08b|06b` switch; the lab's file is not touched).

  PY chat_nights_08b.py --body 08b --wake exact|kept --name t1 --script talk.txt
     --body 08b  Qwen3.5-0.8B (body_08b.Body08B): her window is APPEND-ONLY (one growing token list, fed once; a new
                 message only adds its own tokens); thinking off; add-on slots per block kind; the watcher's layer,
                 centre and cut-off from watcher_08b/ (remade on this body by w_08b.py).
     --wake      (08b only, REQUIRED: the lab picked per run) exact = when another add-on wakes, the whole window is read again under
                 the new weights; kept = what was read stays, only new tokens are read with the add-on.
     --body 06b  the lab's Qwen3-0.6B body from chat_nights.py, unchanged.
  Side generations (practice questions at compaction, the read after) use a scratch window and never touch hers.
  The 06b body and the stand-in keep the lab's behaviour; `--selftest` runs the lab's logic test AND the append-only test.

(the original file's text follows)
  PY chat_nights.py --name mytalk                      a talk; her window fills; at --compact_at tokens the night fires by itself
  PY chat_nights.py --name t1 --script talk.txt        the same from a file of lines (one message or command a line)
  PY chat_nights.py --selftest                         the logic with a stand-in body (no model, no lock)

Commands inside a talk:  /right <answer>  the right answer to her last answer (kept for the night)
                         /site <what you want>   she writes one web page; the chat saves it and gives a localhost link
                         /aside <text>    said to her and answered, but never a lesson for the night
                         /night           compaction now      /clear   empty her window, no night (to ask with nothing in view)
                         /status          tokens in her window, the threshold, stretches, add-ons      /quit

What happens at compaction: every turn of the stretch goes to the store on disk word for word; the night trains ONE new
small add-on on (i) what was corrected with /right and (ii) practice questions and answers SHE writes about what she was
told; her window is cleared but for the last two exchanges. Afterwards the add-ons are kept apart: at each message the
watcher (her layer-14 state with every add-on asleep, centred, cosine) looks at the 5 nearest stored things; the stretch
owning most of them wakes its add-on; nothing near = the plain model. With --voice the nearest stored exchange is also
put in view. The night's recipe is the routed night's (rank 16 / alpha 32 on the seven matrices of the 28 blocks, AdamW
lr 2e-4, batch 8, float32). Holds the Mac's model lock while open."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import re
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
# release: lora.py comes from code/nights; NIGHTS_DATA's watcher files (watcher_choice.json, centre_vec.npy: the same
# bytes the lab read from its inner_voice/out); CHAT_LOCK = a lock file (the lab's machine lock; default: a temp file);
# CHAT_RUNS = where the talks are written; CHAT_DEVICE = the torch device (the lab: 'mps')
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'nights'))
sys.path.insert(0, HERE)
IVOUT = os.path.join(os.environ.get('NIGHTS_DATA', os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'nights')),
                     'routed', 'sibling_copies')
W08 = os.path.join(HERE, 'watcher_08b')   # the 0.8B body's watcher (not shipped: the release runs the 0.6B body)
LOCK = os.environ.get('CHAT_LOCK', os.path.join(__import__('tempfile').gettempdir(), 'nights_chat.lock'))
RUNS = os.environ.get('CHAT_RUNS', os.path.join(HERE, 'runs'))
DEV = os.environ.get('CHAT_DEVICE', 'mps')
MODEL = 'Qwen/Qwen3-0.6B'
PRACTICE = ("Write {n} short questions about the text above, each followed by its answer, in this form:\n"
            "Q: <question>\nA: <answer>")
VOICE = '(Something like this came up before.)'
SUMMARY = 'Write a short summary of what has been done so far and what to do next.'
NUDGE = 'Continue.'
SITE = 'Write one complete HTML file, with its CSS and any JavaScript inside it. Give only the file.'
SITE_MAX = 10000      # new tokens for one page (the lab, 21 Nov ~00:05: the candidate pages are 2,700 to 8,800 of her tokens; the lab's 0.6B chat: 2,500)
MAXPAIR = 1024


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def parse_qa(text):
    """Her practice lines -> [(question, answer)]."""
    pairs, q = [], None
    for line in text.split('\n'):
        m = re.match(r'^\s*\**Q\d*\**\s*[:.)]\s*\**\s*(.+?)\s*$', line)
        if m:
            q = m.group(1).strip()
            continue
        m = re.match(r'^\s*\**A\d*\**\s*[:.)]\s*\**\s*(.+?)\s*$', line)
        if m and q:
            pairs.append((q, m.group(1).strip()))
            q = None
    return pairs


# ------------------------------------------------------------------------------------------------ the body
class Body:
    """Qwen3-0.6B on the Mac's GPU, wrapped once with empty add-on slots (B = 0 is the plain model). She talks in
    16-bit (her window's memory is halved); for a night she is turned to float32, as the routed night trains, and back."""

    def __init__(self):
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import lora
        self.torch, self.lora = torch, lora
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.mdl = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
        lora.wrap(self.mdl)
        self.mods = [getattr(getattr(layer, t.split('.')[0]), t.split('.')[1])
                     for layer in self.mdl.model.layers for t in lora.TARGETS]
        self.im_end = self.tok.convert_tokens_to_ids('<|im_end|>')
        self.eos = {self.im_end, self.tok.eos_token_id}
        self.ram = {}                      # add-on path -> its state, kept in memory
        self.awake = None
        self.sleep()
        self.past, self.fed = None, []     # her window as already read: the key-value cache and its tokens

    # ---- add-ons
    def sleep(self):
        for m in self.mods:
            m.B.data.zero_()
        self._set_awake(None)

    def wake(self, path):
        if path == self.awake:
            return
        if path not in self.ram:
            self.ram[path] = self.torch.load(path, map_location='cpu')
        sd = self.ram[path]
        k = 0
        for i, layer in enumerate(self.mdl.model.layers):
            for t in self.lora.TARGETS:
                m = self.mods[k]
                k += 1
                m.A.data.copy_(sd[f'{i}.{t}.A'].to(m.A.device))
                m.B.data.copy_(sd[f'{i}.{t}.B'].to(m.B.device))
        self._set_awake(path)

    def _set_awake(self, path):
        if getattr(self, 'awake', None) != path:
            self.past, self.fed = None, []     # what she read under other weights is not reused
        self.awake = path

    # ---- reading and writing
    def ids(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tok(text, add_special_tokens=False)['input_ids']

    def count(self, messages):
        return len(self.ids(messages))

    def _read(self, ids, chunk=1024):
        """Bring the cache to hold exactly `ids`; returns the logits after the last token."""
        torch = self.torch
        n = 0
        while n < min(len(ids), len(self.fed)) and ids[n] == self.fed[n]:
            n += 1
        n = min(n, len(ids) - 1)               # always read at least the last token again
        if self.past is not None and n < len(self.fed):
            try:
                self.past.crop(n)
            except Exception:                  # noqa: BLE001
                self.past, n = None, 0
        if self.past is None:
            n = 0
        self.fed = list(ids[:n])
        logits = None
        with torch.no_grad():
            for s in range(n, len(ids), chunk):
                x = torch.tensor([ids[s:s + chunk]], device=DEV)
                o = self.mdl(input_ids=x, past_key_values=self.past, use_cache=True)
                self.past = o.past_key_values
                logits = o.logits[0, -1]
                self.fed += ids[s:s + chunk]
        return logits

    def generate(self, messages, max_new=320):
        torch = self.torch
        logits = self._read(self.ids(messages))
        out = []
        with torch.no_grad():
            for _ in range(max_new):
                t = int(torch.argmax(logits))
                if t in self.eos:
                    break
                out.append(t)
                o = self.mdl(input_ids=torch.tensor([[t]], device=DEV), past_key_values=self.past, use_cache=True)
                self.past = o.past_key_values
                logits = o.logits[0, -1]
                self.fed.append(t)
        return self.tok.decode(out, skip_special_tokens=True).strip()

    def embed(self, texts, bs=8):
        """The watcher's state: layer 14, mean over the text's tokens, first token dropped, every add-on asleep."""
        torch = self.torch
        was = self.awake
        keep = (self.past, self.fed)
        if was is not None:
            for m in self.mods:
                m.B.data.zero_()
        self.tok.padding_side = 'right'
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok([t[:6000] for t in texts[i:i + bs]], return_tensors='pt', padding=True, add_special_tokens=False)
            with torch.no_grad():
                h = self.mdl.model(input_ids=b['input_ids'].to(DEV), attention_mask=b['attention_mask'].to(DEV),
                                   output_hidden_states=True, use_cache=False).hidden_states[14].float()
            m = b['attention_mask'].clone()
            m[:, 0] = 0
            m = m.to(DEV).unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy())
        if was is not None:                    # the same weights come back, so what she had read stays good
            sd = self.ram[was]
            k = 0
            for i, layer in enumerate(self.mdl.model.layers):
                for t in self.lora.TARGETS:
                    self.mods[k].B.data.copy_(sd[f'{i}.{t}.B'].to(self.mods[k].B.device))
                    k += 1
        self.past, self.fed = keep
        return np.concatenate(out)

    # ---- the night
    def night(self, pairs, steps, path, seed=1120, log=print):
        """A FRESH add-on trained on (question, answer) pairs: the routed night's recipe; `steps` steps of batch 8."""
        torch = self.torch
        self.past, self.fed = None, []
        (torch.mps.empty_cache() if DEV == 'mps' else None)
        self.mdl.float()
        data = []
        for q, a in pairs:
            qi = self.ids([{'role': 'user', 'content': q}])
            ai = self.tok(a, add_special_tokens=False)['input_ids'] + [self.im_end]
            if len(qi) + len(ai) <= MAXPAIR:
                data.append((qi, ai))
        torch.manual_seed(seed)
        for m in self.mods:
            torch.nn.init.kaiming_uniform_(m.A, a=math.sqrt(5))
            m.B.data.zero_()
            m.A.requires_grad_(True)
            m.B.requires_grad_(True)
        mdl = self.mdl
        mdl.config.use_cache = False
        mdl.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        mdl.train()
        opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.0)
        rng = random.Random(seed)
        t0, step, last = time.time(), 0, None
        exact = getattr(self, 'night_mode', 'flat') == 'exact'     # round 3: a falling step size + replay-or-2x stop
        limit, replay, done = (2 * steps if exact else steps), [], False

        def lr_at(i):
            if not exact or i < steps / 3:
                return 2e-4
            return 5e-5 if i < 2 * steps / 3 else 2e-5
        while step < limit and not done:
            order = list(range(len(data)))
            rng.shuffle(order)
            for s in range(0, len(order), 8):
                if step >= limit or done:
                    break
                for g in opt.param_groups:
                    g['lr'] = lr_at(step)
                bt = [data[j] for j in order[s:s + 8]]
                ml = max(len(q) + len(a) for q, a in bt)
                ids_t = torch.full((len(bt), ml), self.tok.pad_token_id, dtype=torch.long)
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
                last = float(loss.detach())
                if exact and step >= steps and (step - steps) % 25 == 0:
                    r = self._replay(data)
                    r['step'] = step
                    replay.append(r)
                    done = r['all']
        if exact and (not replay or replay[-1]['step'] != step):      # the stop itself is always checked
            r = self._replay(data)
            r['step'] = step
            replay.append(r)
        mdl.gradient_checkpointing_disable()
        mdl.config.use_cache = True
        mdl.eval()
        for p in mdl.parameters():
            p.requires_grad_(False)
        sd = self.lora.lora_state(mdl)
        torch.save(sd, path + '.tmp')
        os.replace(path + '.tmp', path)
        mdl.to(torch.bfloat16)
        self.ram[path] = sd
        self.awake = path                      # the weights now hold this add-on
        self.sleep()
        (torch.mps.empty_cache() if DEV == 'mps' else None)
        out = dict(pairs=len(data), steps=step, sec=round(time.time() - t0, 1), last_loss=None if last is None else round(last, 4))
        if exact:
            out.update(night_mode='exact', old_length=steps, replay_at_old_length=replay[0] if replay else None,
                       replay_at_stop=replay[-1] if replay else None, replay_checks=len(replay))
        return out

    def _replay(self, data, bs=16):
        """teacher-forced greedy check: a lesson replays exactly if at every target position (the end mark included) her top
        token is the target. Counted for number lessons (a 3-digit answer), code-word lessons (one upper-case word) and the rest."""
        torch = self.torch
        mdl = self.mdl
        was = mdl.training
        mdl.eval()
        ok = []
        with torch.no_grad():
            for s0 in range(0, len(data), bs):
                bt = data[s0:s0 + bs]
                ml = max(len(q) + len(a) for q, a in bt)
                ids_t = torch.full((len(bt), ml), self.tok.pad_token_id, dtype=torch.long)
                att = torch.zeros((len(bt), ml), dtype=torch.long)
                rows, cols, tgt, own = [], [], [], []
                for r, (q, a) in enumerate(bt):
                    x = q + a
                    ids_t[r, :len(x)] = torch.tensor(x)
                    att[r, :len(x)] = 1
                    for j in range(len(a)):
                        rows.append(r)
                        cols.append(len(q) + j - 1)
                        tgt.append(a[j])
                        own.append(r)
                hid = mdl.model(input_ids=ids_t.to(DEV), attention_mask=att.to(DEV), use_cache=False).last_hidden_state
                pred = mdl.lm_head(hid[torch.tensor(rows, device=hid.device), torch.tensor(cols, device=hid.device)]).argmax(-1).cpu().tolist()
                good = [True] * len(bt)
                for o, p_, t_ in zip(own, pred, tgt):
                    if p_ != t_:
                        good[o] = False
                ok += good
        if was:
            mdl.train()
        res = dict(numbers=[0, 0], code_words=[0, 0], other=[0, 0])
        for (q, a), g in zip(data, ok):
            txt = self.tok.decode([t for t in a if t != self.im_end]).strip()
            kind = 'numbers' if re.fullmatch(r'\d{3}\.?', txt) else 'code_words' if re.fullmatch(r'[A-Z]+\.?', txt) else 'other'
            res[kind][0] += int(g)
            res[kind][1] += 1
        res['all'] = all(ok)
        return res


class StandIn:
    """No model: for the logic test. States are bags of words; she 'answers' with what a woken add-on was trained on."""

    def __init__(self):
        self.awake, self.know, self.d = None, {}, 256

    def sleep(self):
        self.awake = None

    def wake(self, path):
        self.awake = path

    def count(self, messages):
        return sum(len(m['content'].split()) + 4 for m in messages)

    def _vec(self, text):
        v = np.zeros(self.d, dtype=np.float32)
        for w in re.findall(r'[a-z0-9]+', text.lower()):
            if len(w) > 3:
                v += np.random.default_rng(int(hashlib.md5(w.encode()).hexdigest()[:8], 16)).standard_normal(self.d)
        return v

    def embed(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def generate(self, messages, max_new=320):
        last = messages[-1]['content']
        if last.endswith(SITE):
            return '```html\n<!DOCTYPE html><html><body><h1>hello</h1></body></html>\n```'
        if last == SUMMARY:
            return 'So far: several steps were tried. Next: go on.'
        if last == NUDGE:
            self.n = getattr(self, 'n', 0) + 1
            return f'Step {self.n}: consider the lemma number {self.n} about graphs colourings reductions and circuits again.'
        if 'short questions about the text above' in last:
            told = last.split('\n\n')[0]
            w = [x for x in re.findall(r'[A-Za-z0-9]+', told) if len(x) > 3]
            return f'Q: What is said about {w[0]}?\nA: {told}\nQ: What about {w[-1]}?\nA: {told}'
        for q, a in self.know.get(self.awake, []):
            if q.lower() == last.lower():
                return a
        return 'I do not know.'

    def night(self, pairs, steps, path, seed=1120, log=print):
        json.dump(pairs, open(path, 'w'))
        self.know[path] = list(pairs)
        return dict(pairs=len(pairs), steps=steps, sec=0.0, last_loss=None)


class StandInAppend(StandIn):
    """The stand-in with the 0.8B body's window contract: a window is fed once and only grows; a message that is not
    an extension of what was fed opens a new window (counted); scratch generations never touch it; in 'exact' mode a
    change of the awake add-on under a non-empty window is a re-read (counted)."""

    def __init__(self, wake_mode='exact'):
        super().__init__()
        self.wake_mode, self.fed_msgs, self.read_under = wake_mode, [], None
        self.fresh = self.extends = self.rereads = self.scratch_calls = 0
        self.pending = None

    def count(self, messages):
        return super().count(messages)

    def generate(self, messages, max_new=320, scratch=False):
        out = super().generate(messages, max_new)
        if scratch:
            self.scratch_calls += 1
            return out
        n = len(self.fed_msgs)
        ext = n > 0 and messages[:n] == self.fed_msgs
        if not ext:
            self.fresh += 1
            self.read_under = self.awake
        else:
            self.extends += 1
            if self.wake_mode == 'exact' and self.read_under != self.awake:
                self.rereads += 1
                self.read_under = self.awake
        self.fed_msgs = [dict(m) for m in messages] + [{'role': 'assistant', 'content': out}]
        return out

    def export(self):
        return dict(fed=[0] * sum(len(m['content']) for m in self.fed_msgs), msgs=self.fed_msgs)

    def restore(self, d):
        if d and d.get('fed'):
            self.fed_msgs = [dict(x) for x in d['msgs']]


# ------------------------------------------------------------------------------------------------ the talk
class Talk:
    def __init__(self, body, d, compact_at, min_steps, practice, cut, voice, keep_last=2, mu=None, say=print,
                 summary=False, no_night=False, own=False, holdout=False):
        self.b, self.dir, self.compact_at, self.min_steps = body, d, compact_at, min_steps
        self.practice, self.cut, self.voice, self.keep_last, self.say = practice, cut, voice, keep_last, say
        os.makedirs(os.path.join(d, 'addons'), exist_ok=True)
        self.mu = mu
        self.summary, self.no_night, self.own, self.holdout = summary, no_night, own, holdout
        self.exact, self.last_from_store = True, False      # an exact repeat of a corrected thing comes back from the disk as it was
        self.clean_call, self.last_clean = False, None      # round 4: a found moment is answered by a second, clean call
        self.repair_copies = False                          # round 4: a practice copy of a corrected question never contradicts it
        self.task = None                 # the first thing he said in this talk (kept in view when a summary is kept)
        self.window = []                 # her window: the running talk
        self.turns = []                  # the stretch being lived (not yet stored)
        self.pending = None              # her last answer, waiting for a /right
        self.entries, self.vecs = [], None
        self.stretch = 1
        self._load()

    # ---- disk
    def _p(self, name):
        return os.path.join(self.dir, name)

    def _load(self):
        if os.path.exists(self._p('store.jsonl')):
            self.entries = [json.loads(l) for l in open(self._p('store.jsonl')) if l.strip()]
            self.vecs = np.load(self._p('vecs.npy')) if os.path.exists(self._p('vecs.npy')) else None
        if os.path.exists(self._p('state.json')):
            st = json.load(open(self._p('state.json')))
            self.stretch = st['stretch']
            self.window, self.turns, self.task = st.get('window', []), st.get('turns', []), st.get('task')
            self.pending = self.turns[-1] if self.turns else None
            if st.get('fed') and hasattr(self.b, 'restore'):
                self.b.restore(st['fed'])        # the same tokens she had read, not a re-render

    def _save(self):
        tmp = self._p('state.json.tmp')
        st = dict(stretch=self.stretch, window=self.window, turns=self.turns, task=self.task, written=now())
        if hasattr(self.b, 'export'):
            st['fed'] = self.b.export()
        json.dump(st, open(tmp, 'w'), ensure_ascii=False)
        os.replace(tmp, self._p('state.json'))

    def _side(self, messages, max_new):
        """A side generation (practice, the read after): never in her running window."""
        if hasattr(self.b, 'export'):
            return self.b.generate(messages, max_new=max_new, scratch=True)
        return self.b.generate(messages, max_new=max_new)

    def _log(self, **kw):
        with open(self._p('log.jsonl'), 'a') as f:
            f.write(json.dumps(dict(t=now(), **kw), ensure_ascii=False) + '\n')

    def addon(self, k):
        p = os.path.join(self.dir, 'addons', f'stretch_{k}.pt')
        return p if os.path.exists(p) else None

    def state_of(self, texts):
        e = self.b.embed(texts)
        return unit(e - self.mu) if self.mu is not None else unit(e)

    # ---- the watcher
    def watch(self, text):
        """-> (the stretch whose add-on wakes or None, the nearest stored entry or None, its cosine)"""
        if self.vecs is None or not len(self.entries):
            return None, None, 0.0
        v = self.state_of([text])[0]
        cs = self.vecs @ v
        top = [j for j in np.argsort(-cs, kind='stable')[:5] if cs[j] > self.cut]
        if not top:
            return None, None, float(cs.max())
        votes = {}
        for j in top:
            k = self.entries[j]['stretch']
            if self.addon(k):
                votes[k] = votes.get(k, 0) + 1
        k = None
        if votes:
            best = max(votes.values())
            tied = [s for s, n in votes.items() if n == best]
            k = next(self.entries[j]['stretch'] for j in top if self.entries[j]['stretch'] in tied)
        return k, self.entries[top[0]], float(cs[top[0]])

    def exact_hit(self, text):
        """The exact moment, from the disk: a stored thing with this very text and a right answer given for it (the latest wins)."""
        t = text.strip()
        for e in reversed(self.entries):
            if e.get('kind') == 'corrected' and e['text'].strip() == t:
                return e
        return None

    # ---- one message
    def message(self, text, watch_text=None, kind=None, max_new=320):
        if self.task is None:
            self.task = text
        if self.window and self.b.count(self.window + [{'role': 'user', 'content': text}]) >= self.compact_at:
            self.compact('her window reached the threshold')      # first the compaction, then the watcher looks (the lab's fix, 20 Nov)
        k, near, c = self.watch(watch_text or text)
        if k is None:
            self.b.sleep()
        else:
            self.b.wake(self.addon(k))
        content = text
        if self.voice and near is not None:
            content = f"{VOICE}\n{near['text']}\n{near.get('reply') or ''}\n\n{text}".strip()
        self.window.append({'role': 'user', 'content': content})
        tg = time.time()
        hit = self.exact_hit(watch_text or text) if self.exact else None
        self.last_from_store = hit is not None
        if hit is not None and hasattr(self.b, 'last_gen'):
            self.b.last_gen = dict(n=0, eos=True)
        self.last_clean = None
        if hit is not None:
            out = hit['reply']                                     # looked up, not written again
        elif self.clean_call and k is not None:
            tc = time.time()                                       # the same body, that stretch's add-on, only the question in view
            out = self._side([{'role': 'user', 'content': text}], max_new)
            self.last_clean = round(time.time() - tc, 3)
        else:
            out = self.b.generate(self.window, max_new=max_new)
        tg = time.time() - tg
        self.window.append({'role': 'assistant', 'content': out})
        kind = kind or ('asked' if '?' in text else 'told')
        turn = dict(stretch=self.stretch, kind=kind, text=text, reply=out, right=None, woke=k, near=round(c, 3), t=now())
        self.turns.append(turn)
        self.pending = turn
        lg = getattr(self.b, 'last_gen', None) or {}
        self._log(event='turn', stretch=self.stretch, kind=kind, woke=k, near=round(c, 3), tokens=self.b.count(self.window),
                  turn_sec=round(tg, 2), wrote=lg.get('n'), window_fed=len(getattr(self.b, 'fed', []) or []),
                  clean_sec=self.last_clean, from_disk=self.last_from_store,
                  engine=None if self.last_from_store else getattr(self.b, 'last_timing', None))
        self._save()
        return out, k, c                 # a full window is compacted at the NEXT message, so a /right can still land

    def right(self, ans):
        if self.pending is None:
            return False
        self.pending['right'] = ans
        return True

    # ---- compaction: the store, the night, the cleared window
    def compact(self, why):
        k = self.stretch
        self.say(f'(compaction {k}: {why}; {self.b.count(self.window)} tokens in her window)')
        self.b.sleep()
        pairs, lessons = [], []
        for t in self.turns:
            if t['right'] and t['kind'] != 'aside':
                pairs.append((t['text'], t['right']))
                lessons.append(dict(stretch=k, kind='corrected', text=t['text'], reply=t['right']))
        summ = None
        if self.summary and self.window:
            summ = self.b.generate(self.window + [{'role': 'user', 'content': SUMMARY}], max_new=400)
        hold = []

        def practise(text, kind):
            """She writes practice questions about `text`. In stretch 1 of a held-out run one more is asked for and the
            LAST one is kept OUT of the night and out of the store: it is asked after the last compaction."""
            if self.practice <= 0 or (self.no_night and k > 1):
                return
            n = self.practice + (1 if self.holdout and k == 1 else 0)
            got = parse_qa(self._side([{'role': 'user', 'content': text + '\n\n' + PRACTICE.format(n=n)}], 60 * n))[:n]
            if self.holdout and k == 1 and len(got) >= 2:
                q, a = got.pop()
                hold.append(dict(q=q, a=a, about=text[:300]))
            for q, a in got:
                pairs.append((q, a))
                lessons.append(dict(stretch=k, kind=kind, text=q, reply=a, about=text[:200]))

        for t in self.turns:
            if t['kind'] == 'told':
                practise(t['text'], 'practice')
        if self.own:
            for t in self.turns:
                if t['kind'] != 'aside' and len(t['reply'].split()) >= 12:
                    practise(t['reply'], 'own_practice')
        dropped = 0
        if self.repair_copies:                                     # the corrected value wins over her practice copy of the same question
            corr = {t['text'].strip(): t['right'].strip() for t in self.turns if t['right'] and t['kind'] != 'aside'}
            bad = lambda q, a: q.strip() in corr and a.strip() != corr[q.strip()]   # noqa: E731
            n0 = len(pairs)
            pairs = [(q, a) for q, a in pairs if not bad(q, a)]
            lessons = [x for x in lessons if not (x['kind'] != 'corrected' and bad(x['text'], x['reply']))]
            dropped = n0 - len(pairs)
            self.say(f'(repair: {dropped} practice copies of a corrected question with another answer dropped)')
        for x in (self.extra_lessons(k, self.turns) if getattr(self, 'extra_lessons', None) else []):
            pairs += [(x['q'], x['a'])] * x.get('reps', 1)          # lessons made by code (the lossless read, round 2)
            if x.get('store', True):
                lessons.append(dict(stretch=k, kind=x['kind'], text=x['q'], reply=x['a']))
        json.dump([dict(q=x['text'], a=x['reply'], kind=x['kind']) for x in lessons], open(self._p(f'lessons_s{k}.json'), 'w'), ensure_ascii=False, indent=1)
        if k == 1 and self.holdout:
            json.dump(hold, open(self._p('heldout_s1.json'), 'w'), ensure_ascii=False, indent=1)
        info = None
        if pairs and not self.no_night:
            steps = max(self.min_steps, math.ceil(2 * len(pairs) / 8))
            path = os.path.join(self.dir, 'addons', f'stretch_{k}.pt')
            self.say(f'(the night: {len(pairs)} lessons, {steps} steps ...)')
            info = self.b.night(pairs, steps, path)
            self.say(f"(the night is done: {info['sec']} s; add-on stretch_{k})")
        else:
            self.say('(no night: ' + ('this arm keeps only the summary' if self.no_night else 'nothing to learn from in this stretch') + ')')
        new = [dict(stretch=k, kind='own', text=t['reply'], reply='', t=t['t']) if t['kind'] in ('nudge', 'aside')
               else dict(stretch=k, kind=t['kind'], text=t['text'], reply=t['right'] or t['reply'], t=t['t']) for t in self.turns]
        new = [e for e in new if e['text'].strip()] + lessons
        if new:
            v = self.state_of([e['text'] for e in new])
            self.vecs = v if self.vecs is None else np.concatenate([self.vecs, v])
            self.entries += new
            with open(self._p('store.jsonl'), 'a') as f:
                for e in new:
                    f.write(json.dumps(e, ensure_ascii=False) + '\n')
            np.save(self._p('vecs.npy'), self.vecs)
        tail = self.window[-2 * self.keep_last:] if self.keep_last else []
        self.window = ([{'role': 'user', 'content': self.task}, {'role': 'assistant', 'content': summ}] if summ else []) + tail
        self.turns, self.pending = [], None
        self.stretch = k + 1
        self._save()
        self._log(event='compaction', stretch=k, why=why, lessons=len(pairs), night=info, stored=len(new), summary=summ,
                  repair_dropped=dropped)
        return info

    def read_after(self, n_ask=20, seed=1120):
        """After the last compaction: (a) what she still has of STRETCH 1, asked with nothing in view (her own practice
        questions about stretch 1; right = half or more of the stored answer's words are in her answer and the reverse:
        an inner dial, not a public score); (b) how much she repeats herself: for her own turns of stretches 2 and on, the
        share whose nearest own turn of an EARLIER stretch is closer than 0.9."""
        def f1(a, b):
            x, y = re.findall(r'[a-z0-9]+', a.lower()), re.findall(r'[a-z0-9]+', b.lower())
            if not x or not y:
                return 0.0
            common = sum(min(x.count(w), y.count(w)) for w in set(x))
            if not common:
                return 0.0
            p, r = common / len(x), common / len(y)
            return 2 * p * r / (p + r)
        res = dict(written=now(), stretches_done=self.stretch - 1, no_night=self.no_night)
        lp = self._p('heldout_s1.json') if os.path.exists(self._p('heldout_s1.json')) else self._p('lessons_s1.json')
        qa = json.load(open(lp)) if os.path.exists(lp) else []
        random.Random(seed).shuffle(qa)
        res['questions_from'] = os.path.basename(lp)
        for name, in_view in (('recall_stretch1', False), ('recall_stretch1_store_in_view', True)):
            rows = []
            for x in qa[:n_ask]:
                k, near, c = self.watch(x['q'])
                if k is None:
                    self.b.sleep()
                else:
                    self.b.wake(self.addon(k))
                content = x['q']
                if in_view and near is not None:
                    content = f"{VOICE}\n{near['text']}\n{near.get('reply') or ''}\n\n{x['q']}".strip()
                ans = self._side([{'role': 'user', 'content': content}], 80)
                rows.append(dict(q=x['q'], stored=x['a'], she=ans, woke=k, near=round(c, 3), f1=round(f1(ans, x['a']), 3)))
            res[name] = dict(asked=len(rows), right=sum(r['f1'] >= 0.5 for r in rows), mean_f1=round(float(np.mean([r['f1'] for r in rows])), 3) if rows else None, rows=rows)
        own = [(e['stretch'], j) for j, e in enumerate(self.entries) if e['kind'] == 'own']
        later = [(s_, j) for s_, j in own if s_ >= 2]
        near = []
        for s_, j in later:
            prev = [i for t_, i in own if t_ < s_]
            if prev:
                near.append(float((self.vecs[prev] @ self.vecs[j]).max()))
        res['repeats'] = dict(own_turns_later=len(near), share_over_0_9=round(float(np.mean([v > 0.9 for v in near])), 3) if near else None, mean_nearest=round(float(np.mean(near)), 3) if near else None)
        json.dump(res, open(self._p('read_after.json'), 'w'), ensure_ascii=False, indent=1)
        return res

    def status(self):
        return (f'{self.b.count(self.window) if self.window else 0} tokens in her window; the night fires at {self.compact_at}; '
                f'stretch {self.stretch}; stored {len(self.entries)}; add-ons '
                f'{sum(1 for k in range(1, self.stretch) if self.addon(k))}')


def run(talk, lines, out=print):
    for raw in lines:
        s = raw.rstrip('\n')
        if not s.strip() or s.lstrip().startswith('#'):
            continue
        out(f'> {s}')
        if s == '/quit':
            break
        if s == '/status':
            out(f'({talk.status()})')
        elif s == '/night':
            talk.compact('asked for')
        elif s == '/clear':
            talk.window, talk.pending = [], None
            out('(her window is empty)')
        elif s.startswith('/site'):
            ans, k, c = talk.message(s[5:].strip() + '\n\n' + SITE, kind='asked', max_new=SITE_MAX)
            link = save_site(talk, ans)
            out(f"(she wrote {len(ans)} characters; " + (f'her page: {link})' if link else 'no page found in what she wrote)'))
        elif s.startswith('/aside'):
            ans, k, c = talk.message(s[6:].strip(), kind='aside')
            out(f"{ans}\n   [said to her, never a lesson]")
        elif s.startswith('/right'):
            out('(kept for the night)' if talk.right(s[6:].strip()) else '(nothing to correct yet)')
        else:
            ans, k, c = talk.message(s)
            out(f"{ans}\n   [" + ('from the disk: the exact thing, as it was corrected' if talk.last_from_store else ('add-on of stretch ' + str(k) + ' awake' if k else 'plain')) + f"; nearest stored {c:.2f}{window_note(talk)}]")


def window_note(talk):
    """The 0.8B body: tokens in her window as read, and the re-reads so far (exact mode)."""
    st = getattr(talk.b, 'stats', None)
    if st is None:
        return ''
    return f"; window {len(talk.b.fed)} tokens; re-reads {st['rereads']} ({st['reread_tokens']} tokens, {st['reread_sec']:.1f} s)"


_SERVED = {}


def save_site(talk, text, port=8765):
    """Her page -> runs/<name>/site/index.html (+ a numbered copy), served on this Mac only while the chat is open."""
    m = re.search(r'```(?:html)?\s*\n(.*?)(?:```|\Z)', text, flags=re.S | re.I)
    page = m.group(1) if m else None
    if page is None:
        i = text.lower().find('<!doctype')
        i = i if i >= 0 else text.lower().find('<html')
        page = text[i:] if i >= 0 else None
    if not page or '<' not in page:
        return None
    d = os.path.join(talk.dir, 'site')
    os.makedirs(d, exist_ok=True)
    n = len([f for f in os.listdir(d) if f.startswith('page_')]) + 1
    for name in ('index.html', f'page_{n}.html'):
        open(os.path.join(d, name), 'w').write(page)
    if d not in _SERVED:
        import functools
        import http.server
        import threading
        try:
            srv = http.server.ThreadingHTTPServer(('127.0.0.1', port), functools.partial(http.server.SimpleHTTPRequestHandler, directory=d))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            _SERVED[d] = port
        except OSError:
            return os.path.join(d, 'index.html')
    return f'http://localhost:{_SERVED[d]}/  (file: {os.path.join(d, "index.html")})'


def self_task(talk, task, until, max_minutes, out=print):
    """She works on one task by herself: the task, then the same nudge; the watcher looks at what SHE last wrote.
    Returns 0 when `until` compactions are done and the read is written, 75 when the time is up (run again to go on)."""
    t0 = time.time()
    if talk.task is None:
        out(f'> {task}')
        ans, k, c = talk.message(task)
        out(ans)
    while talk.stretch <= until:
        if time.time() - t0 > max_minutes * 60:
            return 75
        last = talk.window[-1]['content'] if talk.window else task
        ans, k, c = talk.message(NUDGE, watch_text=last, kind='nudge')
        out(f"> {NUDGE}\n{ans}\n   [{'add-on of stretch ' + str(k) + ' awake' if k else 'plain'}; nearest stored {c:.2f}; stretch {talk.stretch}]")
    res = talk.read_after()
    out('READ AFTER ' + json.dumps({k: ({x: y for x, y in v.items() if x != 'rows'} if isinstance(v, dict) else v) for k, v in res.items()}))
    return 0


def selftest(make=StandIn):
    import shutil
    import tempfile
    d = tempfile.mkdtemp(prefix='chat_nights_selftest_')
    said = []
    t = Talk(make(), d, compact_at=60, min_steps=8, practice=2, cut=0.3, voice=False, say=said.append)
    run(t, ['The zorplex engine was built in Gdansk by Halina.', 'What colour is the sky?', '/right blue',
            'The quimby valve opens at ninety degrees.', 'Tell me more about valves and engines please.'], out=said.append)
    assert t.stretch >= 2, ('no compaction fired', said)
    assert t.addon(1), 'no add-on written for stretch 1'
    t.compact('selftest')
    assert len(t.window) <= 4, ('the window was not cleared', len(t.window))
    assert os.path.exists(os.path.join(d, 'store.jsonl')) and t.vecs is not None and len(t.entries) == len(t.vecs)
    kinds = {e['kind'] for e in t.entries}
    assert {'corrected', 'practice', 'told'} <= kinds, kinds
    run(t, ['/clear'], out=said.append)
    t.exact = False
    ans, k, c = t.message('What colour is the sky?')
    assert k == 1 and ans == 'blue' and not t.last_from_store, ('the corrected thing did not come back from the add-on', ans, k, c)
    t.exact = True
    ans, k, c = t.message('What colour is the sky?')
    assert ans == 'blue' and t.last_from_store, ('the exact repeat did not come back from the disk', ans)
    ans, k, c = t.message('What colour is the sky at night?')
    assert not t.last_from_store, 'a different question was answered from the disk'
    ans, k, c = t.message('How do I bake sourdough bread tomorrow?')
    assert k is None, ('an unrelated message woke an add-on', k, c)
    t2 = Talk(make(), d, compact_at=60, min_steps=8, practice=2, cut=0.3, voice=False, say=said.append)
    assert t2.stretch == t.stretch and len(t2.entries) == len(t.entries), 'the store did not come back from disk'
    assert parse_qa('Q: a?\nA: b\n**Q2:** c?\n**A2:** d') == [('a?', 'b'), ('c?', 'd')]
    run(t2, ['/site a page that says hello', '/aside this is said by the driver'], out=said.append)
    assert os.path.exists(os.path.join(d, 'site', 'index.html')) and '<h1>hello</h1>' in open(os.path.join(d, 'site', 'index.html')).read()
    t2.compact('selftest 2')
    assert not any('said by the driver' in e['text'] for e in t2.entries), 'an aside was stored as a lesson source'
    d2 = tempfile.mkdtemp(prefix='chat_nights_selftest_')
    for no_night in (False, True):
        dd = os.path.join(d2, 'nn' if no_night else 'n')
        os.makedirs(dd)
        u = Talk(make(), dd, compact_at=90, min_steps=8, practice=2, cut=0.3, voice=False, say=said.append, summary=True, no_night=no_night, own=True, holdout=True)
        assert self_task(u, 'Prove the thing.', until=3, max_minutes=0.0, out=said.append) == 75 and u.task == 'Prove the thing.'
        u = Talk(make(), dd, compact_at=90, min_steps=8, practice=2, cut=0.3, voice=False, say=said.append, summary=True, no_night=no_night, own=True, holdout=True)
        assert u.task == 'Prove the thing.' and u.window, 'the state did not come back'
        assert self_task(u, 'Prove the thing.', until=3, max_minutes=5, out=said.append) == 0
        r = json.load(open(os.path.join(dd, 'read_after.json')))
        assert r['stretches_done'] == 3 and r['recall_stretch1']['asked'] > 0 and r['repeats']['own_turns_later'] > 0, r
        assert r['questions_from'] == 'heldout_s1.json' and r['recall_stretch1_store_in_view']['asked'] > 0, r
        held = {x['q'] for x in json.load(open(os.path.join(dd, 'heldout_s1.json')))}
        assert held and not (held & {e['text'] for e in u.entries if e['stretch'] == 1}), 'a held-out question reached the store or the night'
        assert bool(u.addon(1)) == (not no_night), 'the no-night arm trained, or the night arm did not'
        assert u.window[0]['content'] == 'Prove the thing.' and u.window[1]['role'] == 'assistant'
    shutil.rmtree(d2)
    shutil.rmtree(d)
    print('SELFTEST OK:', len(t.entries), 'stored,', t.stretch - 1, 'compaction(s); lines said:', len(said))


def selftest_append():
    """The 0.8B body's window contract on the stand-in: inside a stretch every message only EXTENDS her window (it is
    never re-rendered and read again); a compaction or /clear opens one new window; practice and the read after never
    touch her window; 'exact' re-reads only when another add-on wakes; 'kept' never re-reads; a resumed talk carries
    the window it had."""
    import shutil
    import tempfile
    said = []
    for mode in ('exact', 'kept'):
        d = tempfile.mkdtemp(prefix='chat_nights_08b_selftest_')
        b = StandInAppend(mode)
        t = Talk(b, d, compact_at=10 ** 6, min_steps=8, practice=2, cut=0.3, voice=False, say=said.append)
        t.exact = False                                   # the window contract first; the disk answer is checked below
        run(t, ['The zorplex engine was built in Gdansk by Halina.', 'What colour is the sky?', '/right blue',
                'The quimby valve opens at ninety degrees.', 'Tell me more about valves and engines please.'], out=said.append)
        assert (b.fresh, b.extends, b.rereads) == (1, 3, 0), ('a stretch re-read her window', b.fresh, b.extends, b.rereads)
        run(t, ['/night'], out=said.append)
        assert b.scratch_calls >= 2 and b.fresh == 1, ('practice touched her window', b.scratch_calls, b.fresh)
        run(t, ['What colour is the sky?'], out=said.append)                  # the tail window + this: a new window
        assert b.fresh == 2 and b.awake == t.addon(1), (b.fresh, b.awake)
        run(t, ['How do I bake sourdough bread tomorrow?'], out=said.append)  # nothing near: the add-on sleeps
        assert b.awake is None and b.fresh == 2
        assert b.rereads == (1 if mode == 'exact' else 0), (mode, b.rereads)
        run(t, ['/clear', 'What colour is the sky?'], out=said.append)
        assert b.fresh == 3, b.fresh
        t2 = Talk(StandInAppend(mode), d, compact_at=10 ** 6, min_steps=8, practice=2, cut=0.3, voice=False, say=said.append)
        assert t2.b.fed_msgs == t.window, 'a resumed talk did not carry her window'
        run(t2, ['And the valve?'], out=said.append)
        assert t2.b.fresh == 0 and t2.b.extends == 1, ('a resumed window was re-rendered', t2.b.fresh)
        t2.exact = True                                   # an answer from the disk joins her window unread; the next message extends it
        n_ext = t2.b.extends
        ans, k, c = t2.message('What colour is the sky?')
        assert t2.last_from_store and ans == 'blue' and t2.b.extends == n_ext and t2.window[-1]['content'] == 'blue'
        run(t2, ['And the engine?'], out=said.append)
        assert t2.b.fresh == 0 and t2.b.extends == n_ext + 1, ('a disk answer broke her window', t2.b.fresh, t2.b.extends)
        shutil.rmtree(d)
    print('SELFTEST APPEND-ONLY OK (exact and kept)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='talk')
    ap.add_argument('--script')
    ap.add_argument('--compact_at', type=int, default=24000, help="tokens in her window at which the night fires (the lab's pick: 3/4 of the 32,768 she was trained to)")
    ap.add_argument('--min_steps', type=int, default=200, help='the floor of a night (to be set from the one-day length test)')
    ap.add_argument('--practice', type=int, default=5, help='practice questions she writes about each told thing (0 = none)')
    ap.add_argument('--cut', type=float, default=None, help="the watcher's cut-off (default: the inner voice's chosen one)")
    ap.add_argument('--voice', action='store_true', help='also put the nearest stored exchange in view')
    ap.add_argument('--self_task', help='a task she works on by herself: this first message, then the same nudge until --until compactions')
    ap.add_argument('--until', type=int, default=10)
    ap.add_argument('--max_minutes', type=float, default=18, help='leave after this many minutes with exit code 75 (the state is on disk; run again to go on)')
    ap.add_argument('--summary', action='store_true', help='at compaction she writes her own summary, kept in view (the standard harness)')
    ap.add_argument('--no_night', action='store_true', help='the arm without nights')
    ap.add_argument('--holdout', action='store_true', help='in stretch 1 one practice question a text is kept out of the night and asked after the last compaction')
    ap.add_argument('--own', action='store_true', help='her own turns are a lesson source (practice questions she writes about them)')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--body', choices=('08b', '06b'), default='08b', help='08b = Qwen3.5-0.8B (append-only window); 06b = main\'s Qwen3-0.6B body')
    ap.add_argument('--wake', choices=('exact', 'kept'), default=None, help='08b only, required: what happens to her window when another add-on wakes')
    ap.add_argument('--engine', choices=('torch', 'llama'), default='torch', help='llama = every reply written by llama-server (engine/engine_body.py); the watcher and the nights stay in torch')
    ap.add_argument('--engine_model', default=None, help='the GGUF body for --engine llama (default: main\'s 8-bit 0.6B file, or engine/models/ for the 0.8B)')
    ap.add_argument('--engine_ctx', type=int, default=None, help='the server\'s window (default 32,768 for the 0.6B, 262,144 for the 0.8B)')
    ap.add_argument('--no_exact', action='store_true', help='do not answer an exact repeat of a corrected thing from the disk')
    ap.add_argument('--no_lock', action='store_true', help='do not take the Mac\'s model lock (ONLY when the caller already holds it: hold_runner.py)')
    ap.add_argument('--maxpair', type=int, default=None, help='08b only: the longest night pair in tokens (default 1,024; a web page can be 4,000 to 10,000)')
    a = ap.parse_args()
    if a.selftest:
        selftest()
        selftest(make=StandInAppend)
        return selftest_append()
    if a.body == '08b' and a.wake is None:
        if a.engine == 'llama':
            a.wake = 'exact'                     # the server re-reads on a change of add-on: the only way it has
        else:
            raise SystemExit('--body 08b needs --wake exact or --wake kept (the lab picked per run)')
    if a.engine == 'llama' and a.wake == 'kept':
        raise SystemExit('the engine can only re-read on a change of add-on (exact); kept is the torch body only')
    d = os.path.join(RUNS, a.name)
    os.makedirs(d, exist_ok=True)
    tr = open(os.path.join(d, 'transcript.txt'), 'a')

    def out(s):
        print(s, flush=True)
        tr.write(s + '\n')
        tr.flush()

    wdir = W08 if a.body == '08b' else IVOUT
    choice = json.load(open(os.path.join(wdir, 'watcher_choice.json')))['chosen']
    cut = a.cut if a.cut is not None else choice['cutoff']
    mu = np.load(os.path.join(wdir, 'centre_vec.npy'))
    with open(LOCK, 'w') as lf:
        if not a.no_lock:
            print("(waiting for the Mac's model lock ...)", flush=True)
            fcntl.flock(lf, fcntl.LOCK_EX)
        if a.body == '08b':
            import body_08b
            body = body_08b.Body08B(a.wake, watch_layer=int(str(choice['layer']).lstrip('L')))
            if a.maxpair:
                body.maxpair = a.maxpair
        else:
            body = Body()
        if a.engine == 'llama':
            sys.path.insert(0, os.path.join(HERE, 'engine'))
            import engine_body
            gm = a.engine_model or (os.path.join(HERE, 'engine', 'models', 'Qwen3.5-0.8B-Q8_0.gguf') if a.body == '08b'
                                    else os.environ['BASE_GGUF'])
            body = engine_body.EngineBody(body, gm, 'Qwen/Qwen3.5-0.8B' if a.body == '08b' else MODEL,
                                          a.engine_ctx or (262144 if a.body == '08b' else 32768), d)
            import atexit
            import signal

            def _bye(*_):
                raise SystemExit(143)
            signal.signal(signal.SIGTERM, _bye)            # a timeout's TERM still stops our server

            def _close(b=body):
                b.close()
                line = f'=== {now()} | engine stats ' + json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in b.stats.items()})
                print(line, flush=True)
                with open(os.path.join(d, 'transcript.txt'), 'a') as f2:
                    f2.write(line + '\n')
            atexit.register(_close)
        t = Talk(body, d, a.compact_at, a.min_steps, a.practice, cut, a.voice, mu=mu, say=out,
                 summary=a.summary, no_night=a.no_night, own=a.own, holdout=a.holdout)
        t.exact = not a.no_exact
        out(f'=== {now()} | body {a.body} | engine {a.engine}{" " + os.path.basename(body.gguf_model) if a.engine == "llama" else ""} | wake {a.wake} | watcher layer {choice["layer"]} | {t.status()} | cut {cut} | practice {a.practice} | floor {a.min_steps} steps | voice {a.voice}')
        if a.self_task:
            rc = self_task(t, a.self_task, a.until, a.max_minutes, out)
            out(f'=== {now()} | {"done" if rc == 0 else "hold ends"} | {t.status()}')
            tr.close()
            sys.exit(rc)
        if a.script:
            run(t, open(a.script).read().split('\n'), out=out)
        else:
            def lines():
                while True:
                    try:
                        yield input('you> ')
                    except EOFError:
                        return
            run(t, lines(), out=out)
        out(f'=== {now()} | closed | {t.status()}')


if __name__ == '__main__':
    main()
