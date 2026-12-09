"""HER TALKING ON THE FAST ENGINE (llama.cpp's llama-server), the watcher and the nights in torch exactly as before.

EngineBody wraps a torch body (chat_nights' Qwen3-0.6B Body or body_08b.Body08B) and a llama-server of our own:
- every reply (her running window AND side generations) is written by the server, greedy, with the add-on the watcher
  chose given PER REQUEST (the server holds every add-on converted so far; scale 1 for the awake one, 0 for the rest);
- her window is APPEND-ONLY: one token list `fed` (her own template's per-turn pieces, thinking off; her replies as the
  exact token ids she wrote + '<|im_end|>\\n'), sent whole each time as token ids so that the server's own cache of the
  previous request is a prefix and only the new tokens are read;
- the server runs with --cache-ram 0 (its RAM prompt cache does not track adapters: engine/step1);
- a change of add-on: the server clears the slot and reads the window again (the EXACT way; logged as a re-read);
- after a night (torch): the new add-on is converted to a GGUF adapter by llama.cpp's own converter and the server is
  restarted with it (both timed): the server has no endpoint to load an adapter while it runs."""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'fast_path'))   # release: export_peft, llama_srv
sys.path.insert(0, HERE)
import export_peft  # noqa: E402
import llama_srv as L  # noqa: E402

GEN_PROMPT = '<|im_start|>assistant\n<think>\n\n</think>\n\n'


def _same(a, b):
    return len(a) == len(b) and all(x['role'] == y['role'] and x['content'] == y['content'] for x, y in zip(a, b))


class EngineBody:
    def __init__(self, torch_body, gguf_model, base_id, ctx, log_dir):
        self.tb, self.tok = torch_body, torch_body.tok
        self.gguf_model, self.base_id, self.ctx, self.log_dir = gguf_model, base_id, ctx, log_dir
        os.makedirs(os.path.join(log_dir, 'engine_adapters'), exist_ok=True)
        self.im_end = self.tok.convert_tokens_to_ids('<|im_end|>')
        self.nl = self.tok('\n', add_special_tokens=False)['input_ids']
        self.gen_ids = self.tok(GEN_PROMPT, add_special_tokens=False)['input_ids']
        self.adapters, self.gguf_of = [], {}           # server adapter list (gguf paths); torch add-on path -> index
        self.awake = None
        self.ram = getattr(torch_body, 'ram', {})
        self.stats = dict(requests=0, prompt_tokens_read=0, prompt_sec=0.0, written=0, write_sec=0.0, rereads=0,
                          reread_tokens=0, reread_sec=0.0, conversions=[], restarts=[])
        self.fed, self.fed_msgs, self.pending = [], [], None
        self.server_tokens = []                          # what the server's slot holds (our record)
        self.last_gen = None
        self._start()

    # ------------------------------------------------------------------ the server
    def _start(self):
        t0 = time.time()
        self.srv = L.Server(self.gguf_model, loras=self.adapters, ctx=self.ctx,
                            log=os.path.join(self.log_dir, 'engine_server.log'), extra=('--cache-ram', '0'))
        self.server_tokens = []
        return round(time.time() - t0, 2)

    def restart(self, why):
        self.srv.stop()
        sec = self._start()
        self.stats['restarts'].append(dict(why=why, sec=sec, adapters=len(self.adapters)))
        return sec

    def close(self):
        self.srv.stop()

    def _convert(self, path):
        out_dir = os.path.join(self.log_dir, 'engine_adapters', os.path.basename(path).replace('.pt', ''))
        t0 = time.time()
        export_peft.to_peft(path, out_dir, self.base_id)
        rc, sec, log = export_peft.to_gguf(out_dir, self.base_id, os.path.join(out_dir, 'adapter.gguf'))
        if rc != 0:
            raise RuntimeError(f'adapter conversion failed: {log[-800:]}')
        total = round(time.time() - t0, 2)
        self.stats['conversions'].append(dict(addon=os.path.basename(path), sec=total))
        self.adapters.append(os.path.join(out_dir, 'adapter.gguf'))
        self.gguf_of[path] = len(self.adapters) - 1
        return total

    def preload(self, paths):
        """A resumed talk: every add-on it already has goes onto the server at once (a converted file is reused), one restart."""
        new = False
        for path in paths:
            if path in self.gguf_of:
                continue
            g = os.path.join(self.log_dir, 'engine_adapters', os.path.basename(path).replace('.pt', ''), 'adapter.gguf')
            if os.path.exists(g):
                self.adapters.append(g)
                self.gguf_of[path] = len(self.adapters) - 1
            else:
                self._convert(path)
            new = True
        if new:
            self.restart(f'resume with {len(self.adapters)} add-ons')

    def ensure(self, path):
        """The add-on is on the server (converted + a restart if it was not)."""
        if path is None or path in self.gguf_of:
            return None
        c = self._convert(path)
        r = self.restart(f'new add-on {os.path.basename(path)}')
        return dict(convert_sec=c, restart_sec=r)

    # ------------------------------------------------------------------ add-ons (the torch body stays asleep: the watcher's look needs it so)
    def sleep(self):
        self.awake = None

    def wake(self, path):
        self.ensure(path)
        self.awake = path

    # ------------------------------------------------------------------ the window
    def piece(self, m):
        c = m['content'].strip()
        if m['role'] == 'user':
            return self.tok(f'<|im_start|>user\n{c}<|im_end|>\n', add_special_tokens=False)['input_ids']
        return self.tok(f'{GEN_PROMPT}{c}<|im_end|>\n', add_special_tokens=False)['input_ids']

    def ids(self, messages):
        out = []
        for m in messages:
            out += self.piece(m)
        return out + self.gen_ids

    def count(self, messages):
        n = len(self.fed_msgs)
        base = self.pending if self.pending is not None else self.fed
        if base and len(messages) >= n and _same(messages[:n], self.fed_msgs):
            return len(base) + sum(len(self.piece(m)) for m in messages[n:]) + len(self.gen_ids)
        return len(self.ids(messages))

    def _ask(self, prompt_ids, max_new):
        lora = [dict(id=i, scale=1.0 if (self.awake is not None and self.gguf_of.get(self.awake) == i) else 0.0)
                for i in range(len(self.adapters))]
        common = 0
        for a, b in zip(prompt_ids, self.server_tokens):
            if a != b:
                break
            common += 1
        changed = getattr(self, '_last_lora', None) not in (None, lora)
        r = self.srv.post('/completion', dict(prompt=prompt_ids, n_predict=max_new, temperature=0.0, top_k=1,
                                               cache_prompt=True, return_tokens=True, lora=lora))
        self._last_lora = lora
        t = r.get('timings', {})
        self.stats['requests'] += 1
        self.stats['prompt_tokens_read'] += t.get('prompt_n', 0)
        self.stats['prompt_sec'] += t.get('prompt_ms', 0) / 1000
        self.stats['written'] += t.get('predicted_n', 0)
        self.stats['write_sec'] += t.get('predicted_ms', 0) / 1000
        if changed and common > 64:
            self.stats['rereads'] += 1
            self.stats['reread_tokens'] += t.get('prompt_n', 0)
            self.stats['reread_sec'] += t.get('prompt_ms', 0) / 1000
        toks = list(r.get('tokens') or [])
        while toks and toks[-1] in (self.im_end, self.tok.eos_token_id):
            toks.pop()
        self.server_tokens = list(prompt_ids) + toks
        self.last_timing = dict(prompt_n=t.get('prompt_n'), prompt_ms=t.get('prompt_ms'), written=t.get('predicted_n'),
                                write_ms=t.get('predicted_ms'), lora_changed=changed, common_with_server=common,
                                prompt_len=len(prompt_ids))
        return r, toks

    def generate(self, messages, max_new=320, scratch=False):
        if scratch:
            r, toks = self._ask(self.ids(messages), max_new)
            self.last_gen = dict(n=len(toks), eos=r.get('stop_type') == 'eos')
            return self.tok.decode(toks, skip_special_tokens=True).strip()
        n = len(self.fed_msgs)
        base = self.pending if self.pending is not None else self.fed
        if base and len(messages) >= n and _same(messages[:n], self.fed_msgs):
            prompt = list(base)
            new = messages[n:]
        else:
            prompt, new = [], messages
        for m in new:
            prompt += self.piece(m)
        prompt += self.gen_ids
        r, toks = self._ask(prompt, max_new)
        text = self.tok.decode(toks, skip_special_tokens=True).strip()
        self.fed = prompt + toks + [self.im_end] + self.nl
        self.pending = None
        self.fed_msgs = [dict(role=m['role'], content=m['content']) for m in messages] + [dict(role='assistant', content=text)]
        self.last_gen = dict(n=len(toks), eos=r.get('stop_type') == 'eos')
        return text

    # ------------------------------------------------------------------ disk
    def export(self):
        return dict(fed=list(self.pending if self.pending is not None else self.fed), msgs=self.fed_msgs)

    def restore(self, d):
        if d and d.get('fed'):
            self.pending, self.fed_msgs = list(d['fed']), [dict(x) for x in d['msgs']]

    # ------------------------------------------------------------------ the watcher and the night: torch, as before
    def embed(self, texts):
        self.tb.sleep()
        return self.tb.embed(texts)

    def night(self, pairs, steps, path, **kw):
        info = self.tb.night(pairs, steps, path, **kw)
        self.tb.sleep()
        t0 = time.time()
        conv = self._convert(path)
        rs = self.restart(f'after the night: {os.path.basename(path)}')
        info.update(dict(engine_convert_sec=conv, engine_restart_sec=rs, engine_total_sec=round(time.time() - t0, 2)))
        return info
