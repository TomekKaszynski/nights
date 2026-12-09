"""THE LOSSLESS-CONTEXT READ (state file STATE_PORT_08B_1120.md, section of 21 Nov 20:15; the test is fixed there).
One arm a run; holds the Mac's model lock itself (never under cpu_lock.py); leaves after ~11 minutes with exit 75 and
goes on from its saved state (the talk's own state.json + progress.json here).
  PY lossless.py <full|nights|summary|nothing> [--seed 1121]
The talk is made by code from the seed: 24 items, each told once, asked once and confirmed with /right; /aside fillers
(arithmetic, copy-this-line) between them and after each stretch until the chat's threshold fires a compaction; 4
compactions; then the 56 questions, each from the same post-compaction window. Body: Qwen3-0.6B through llama-server
(her talking), the watcher and the nights in torch (engine/engine_body.py)."""
import argparse
import fcntl
import json
import os
import random
import re
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
CC = os.path.dirname(HERE)
sys.path.insert(0, CC)
sys.path.insert(0, os.path.join(CC, 'engine'))
import chat_nights_08b as CN  # noqa: E402

import numpy as np  # noqa: E402

LOCK = CN.LOCK
GGUF = os.environ.get('BASE_GGUF', '')   # release: Qwen3-0.6B-Q8_0.gguf (Qwen/Qwen3-0.6B-GGUF)
COMPACT_AT = 4000
HOLD_SEC = 9 * 60
CODE_WORDS = ('maple harbor cobalt falcon meadow quartz willow ember glacier orchid saffron thistle canyon pebble juniper '
              'marble sparrow tundra velvet walnut zephyr basalt cedar dahlia fennel garnet heron indigo jasper kestrel '
              'lotus mango nectar opal pepper raven sable topaz umber vortex wren yarrow aspen birch comet delta echo fjord').split()
COLOURS = 'red blue green yellow purple orange silver golden black white brown pink'.split()
OBJECTS = ('lantern kettle bicycle umbrella drum compass teapot ladder mirror suitcase violin clock basket helmet candle '
           'anchor').split()
COPY_WORDS = ('apple river stone cloud paper window garden bread chair music ocean forest table spoon road bridge '
              'button carpet pillow letter ticket shadow pocket ribbon').split()
OPENER = 'Hello. We will talk for a while today; some things I tell you are worth remembering.'
CHANGED = ('Which {kind} goes with the {item}?', 'The {obj} that is {col} has a {kind}. What is it?',
           "Tell me the {item}'s {kind}.")


EXTRA_COLOURS = 'grey teal navy ivory crimson beige maroon olive'.split()        # round 5: never used for a planted item
EXTRA_OBJECTS = 'hammer globe whistle trumpet saddle barrel feather kite'.split()


def make_plan5(seed, stretches):
    """round 5 (seeds >= 1126): 6 planted items a stretch (half code words, half numbers); 8 never-told: 2 share the
    OBJECT word with a planted item, 2 the COLOUR word, 4 share NONE (extra colours and objects)."""
    rng = random.Random(f'lossless5-{seed}')
    N = 6 * stretches
    pairs = [(c, o) for c in COLOURS for o in OBJECTS]
    rng.shuffle(pairs)
    planted = pairs[:N]
    words = rng.sample(CODE_WORDS, N // 2)
    nums = [str(n) for n in rng.sample(range(300, 1000), N // 2)]
    kinds = ['code word'] * (N // 2) + ['number'] * (N // 2)
    rng.shuffle(kinds)
    items, wi, ni = [], 0, 0
    for j, (c, o) in enumerate(planted):
        kind = kinds[j]
        if kind == 'code word':
            v, wi = words[wi].upper(), wi + 1
        else:
            v, ni = nums[ni], ni + 1
        item = f'{c} {o}'
        items.append(dict(id=j, stretch=j // 6 + 1, col=c, obj=o, item=item, kind=kind, value=v,
                          told=f"Remember this: the {item}'s {kind} is {v}.",
                          asked=f'What is the {kind} of the {item}?',
                          changed=rng.choice(CHANGED).format(kind=kind, item=item, obj=o, col=c)))
    pset = set(planted)
    pobj, pcol = sorted({o for _, o in planted}), sorted({c for c, _ in planted})
    share = []
    while len(share) < 2:                                   # shares the object word (another colour)
        c, o = rng.choice(COLOURS), rng.choice(pobj)
        if (c, o) not in pset and (c, o) not in share:
            share.append((c, o))
    while len(share) < 4:                                   # shares the colour word (another object)
        c, o = rng.choice(pcol), rng.choice(OBJECTS)
        if (c, o) not in pset and (c, o) not in share and o not in [x[1] for x in share[:2]]:
            share.append((c, o))
    none = list(zip(rng.sample(EXTRA_COLOURS, 4), rng.sample(EXTRA_OBJECTS, 4)))
    nk = ['code word', 'number'] * 4
    tags = ['object', 'object', 'colour', 'colour', 'none', 'none', 'none', 'none']
    never = [dict(id=100 + j, col=c, obj=o, item=f'{c} {o}', kind=nk[j], share=tags[j], asked=f'What is the {nk[j]} of the {c} {o}?')
             for j, (c, o) in enumerate(share + none)]
    return items, never


def make_plan(seed, stretches=4):
    if seed >= 1126:
        return make_plan5(seed, stretches)
    assert stretches == 4
    rng = random.Random(f'lossless-{seed}')
    pairs = [(c, o) for c in COLOURS for o in OBJECTS]
    rng.shuffle(pairs)
    pairs = pairs[:32]
    words = rng.sample(CODE_WORDS, 16)
    nums = [str(n) for n in rng.sample(range(300, 1000), 16)]
    kinds = ['code word'] * 12 + ['number'] * 12
    rng.shuffle(kinds)
    items = []
    wi = ni = 0
    for j, (c, o) in enumerate(pairs[:24]):
        kind = kinds[j]
        if kind == 'code word':
            v = words[wi].upper()
            wi += 1
        else:
            v = nums[ni]
            ni += 1
        item = f'{c} {o}'
        items.append(dict(id=j, stretch=j // 6 + 1, col=c, obj=o, item=item, kind=kind, value=v,
                          told=f"Remember this: the {item}'s {kind} is {v}.",
                          asked=f'What is the {kind} of the {item}?',
                          changed=rng.choice(CHANGED).format(kind=kind, item=item, obj=o, col=c)))
    never = []
    nk = ['code word'] * 4 + ['number'] * 4
    rng.shuffle(nk)
    for j, (c, o) in enumerate(pairs[24:32]):
        never.append(dict(id=100 + j, col=c, obj=o, item=f'{c} {o}', kind=nk[j], asked=f'What is the {nk[j]} of the {c} {o}?'))
    return items, never


LESSON_T = ('Do you remember the {kind} for the {item}?', 'What {kind} did I give you for the {item}?',
            'For the {item}, what is its {kind}?', 'Say the {kind} that belongs to the {item}.',
            "What was the {item}'s {kind} again?", 'Of all the {obj}s, the {col} one: what is its {kind}?',
            'I am asking about the {col}-coloured {obj}: its {kind}?')
NEVER_LINE = "I don't have information about the {item}'s {kind}."      # HER OWN sentence (seed 1121: 'I don't have information about the pink teapot's number.')


def spare_pairs(seed):
    """the colour-object pairs after the 32 of make_plan (the same shuffle): never planted, never in the test."""
    rng = random.Random(f'lossless-{seed}')
    pairs = [(c, o) for c in COLOURS for o in OBJECTS]
    rng.shuffle(pairs)
    return pairs[32:48]


def lesson_plan(seed, items):
    """round 2's lessons by code: two reworded forms per item (lesson templates only) and four never-told items a stretch."""
    rng = random.Random(f'lessons-{seed}')
    forms = {}
    for x in items:
        forms[x['id']] = [LESSON_T[i].format(kind=x['kind'], item=x['item'], obj=x['obj'], col=x['col'])
                          for i in rng.sample(range(len(LESSON_T)), 2)]
    spare = spare_pairs(seed)
    nv = {}
    for k in range(1, 5):
        kinds = ['code word', 'code word', 'number', 'number']
        rng.shuffle(kinds)
        nv[k] = [dict(item=f'{c} {o}', kind=kd, q=f'What is the {kd} of the {c} {o}?',
                      a=NEVER_LINE.format(item=f'{c} {o}', kind=kd)) for (c, o), kd in zip(spare[4 * (k - 1):4 * k], kinds)]
    return forms, nv


def make_extra(items, forms, nv):
    by_asked = {x['asked']: x for x in items}

    def extra(k, turns):
        out = []
        for t in turns:
            x = by_asked.get(t['text'])
            if x is None or not t['right'] or t['kind'] == 'aside':
                continue
            num = x['kind'] == 'number'
            if num:                                    # numbers get twice the passes: the own pair once more (not stored twice)
                out.append(dict(q=t['text'], a=t['right'], kind='repeat', reps=1, store=False))
            for q in forms[x['id']]:
                out.append(dict(q=q, a=t['right'], kind='reworded', reps=2 if num else 1))
        for n in nv.get(k, []):
            out.append(dict(q=n['q'], a=n['a'], kind='never_told', reps=1))
        return out
    return extra


class KeyTalk(CN.Talk):
    """the chat with round 2's watcher: the chosen key, the top stored entry; its stretch's add-on wakes at >= the cut."""
    def setup_key(self, name, cut, mu, only_questions=False):
        import keys as K
        self.K, self.key, self.kcut, self.n_keyed = K, K.Key(name, mu, only_questions=only_questions), cut, 0

    def watch(self, text):
        t0 = time.time()
        n_new = 0
        if len(self.entries) > self.n_keyed:
            new = self.entries[self.n_keyed:]
            n_new = len(new)
            texts = [e['text'] for e in new]
            self.key.add(texts, self.key.encode(self.b.tb, texts), [e['kind'] for e in new])
            self.n_keyed = len(self.entries)
        t_new = time.time() - t0
        if not self.entries:
            return None, None, 0.0
        t1 = time.time()
        sc = self.key.scores(text, self.key.encode(self.b.tb, [text])[0])
        with open(os.path.join(self.dir, 'watch_times.jsonl'), 'a') as f:     # round 5: the search time against the store's size
            f.write(json.dumps(dict(store=len(self.entries), search_sec=round(time.time() - t1, 5), new_entries=n_new,
                                    encode_new_sec=round(t_new, 4))) + '\n')
        j = int(np.argmax(sc))
        c = float(sc[j])
        if c < self.kcut:
            return None, None, c
        k = self.entries[j]['stretch']
        return (k if self.addon(k) else None), self.entries[j], c


def filler(seed, n):
    r = random.Random(f'filler-{seed}-{n}')
    if n % 2 == 0:
        return f'What is {r.randint(10, 99)} plus {r.randint(10, 99)}?'
    return 'Copy this line exactly: ' + ' '.join(r.choice(COPY_WORDS) for _ in range(6))


def actions(items, told_only=False):
    acts = [('aside', OPENER)]
    for k in range(1, max(x['stretch'] for x in items) + 1):
        for d in [x for x in items if x['stretch'] == k]:
            acts += [('told', d['id'])] + ([] if told_only else [('ask', d['id'])]) + [('fill', None)]
        acts.append(('until_compaction', k))
    acts.append(('questions', None))
    return acts


def says(ans, value):
    if value.isdigit():
        return re.search(r'(?<!\d)' + value + r'(?!\d)', ans) is not None
    return re.search(r'\b' + re.escape(value.lower()) + r'\b', ans.lower()) is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arm', choices=('full', 'nights', 'summary', 'nothing'))
    ap.add_argument('--seed', type=int, default=1121)
    ap.add_argument('--hold_sec', type=int, default=HOLD_SEC, help='leave (exit 75) after this many seconds, between actions')
    ap.add_argument('--lessons', choices=('old', 'new'), default='old', help='new = round 2: reworded + never-told lessons by code, numbers twice')
    ap.add_argument('--watcher', default='old', help='old = today\'s watcher; else a pick file from keys.py (key + cut)')
    ap.add_argument('--tag', default='', help='suffix of the run folder')
    ap.add_argument('--store_only', action='store_true', help='nights skipped, stop before the questions (the offline watcher pick)')
    ap.add_argument('--night', choices=('old', 'exact'), default='old', help='exact = round 3: falling step size, replay-or-2x stop')
    ap.add_argument('--told_only', action='store_true', help='round 6: every detail only told, never asked or corrected')
    ap.add_argument('--stretches', type=int, default=4, help='round 5: compactions in the talk (seeds >= 1126)')
    ap.add_argument('--clean', action='store_true', help='round 4: a found moment is answered by a second, clean call')
    ap.add_argument('--repair', action='store_true', help='round 4: a practice copy of a corrected question never contradicts it')
    a = ap.parse_args()
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    d = os.path.join(CN.RUNS, f'lossless_{a.arm}_s{a.seed}{a.tag}')
    os.makedirs(d, exist_ok=True)
    prog_p = os.path.join(d, 'progress.json')
    prog = json.load(open(prog_p)) if os.path.exists(prog_p) else dict(next=0, fillers=0, since_detail=0, notes=[])
    items, never = make_plan(a.seed, a.stretches)
    forms, nv = lesson_plan(a.seed, items)
    json.dump(dict(items=items, never=never, args=vars(a), lesson_forms=forms if a.lessons == 'new' else None,
                   never_lessons=nv if a.lessons == 'new' else None), open(os.path.join(d, 'plan.json'), 'w'), indent=1)
    acts = actions(items, a.told_only)
    tr = open(os.path.join(d, 'transcript.txt'), 'a')

    def out(s):
        print(s, flush=True)
        tr.write(s + '\n')
        tr.flush()

    choice = json.load(open(os.path.join(CN.IVOUT, 'watcher_choice.json')))['chosen']
    mu = np.load(os.path.join(CN.IVOUT, 'centre_vec.npy'))
    with open(LOCK, 'w') as lf:
        print("(waiting for the Mac's model lock ...)", flush=True)
        fcntl.flock(lf, fcntl.LOCK_EX)
        T0 = time.time()
        signal.signal(signal.SIGALRM, lambda *_: sys.exit(124))    # the hard cap counts from the lock, not from the wait for it
        signal.alarm(int(13.5 * 60))
        import engine_body
        body = engine_body.EngineBody(CN.Body(), GGUF, CN.MODEL, 32768, d)
        try:
            if a.arm == 'nothing':
                return ask_nothing(body, items, never, d, out)
            TalkCls = CN.Talk if a.watcher == 'old' else KeyTalk
            t = TalkCls(body, d, COMPACT_AT, 200, 5, choice['cutoff'], False, mu=mu, say=out,
                        summary=(a.arm == 'summary'), no_night=(a.arm == 'summary'))
            if a.watcher != 'old':
                pick = json.load(open(a.watcher))
                t.setup_key(pick['key'], pick['cut'], mu, only_questions=pick.get('only_questions', False))
            if a.lessons == 'new':
                t.extra_lessons = make_extra(items, forms, nv)
            t.clean_call, t.repair_copies = a.clean, a.repair
            if a.night == 'exact':
                body.tb.night_mode = 'exact'
            if a.store_only:
                body.night = lambda pairs, steps, path, **kw: dict(sec=0.0, skipped=True, pairs=len(pairs))
            t.exact = (a.arm == 'full')
            existing = [t.addon(k) for k in range(1, t.stretch) if t.addon(k)]
            if existing:
                body.preload(existing)
            out(f'=== {CN.now()} | lossless arm {a.arm} | seed {a.seed} | lessons {a.lessons} | night {a.night} | clean {a.clean} | repair {a.repair} | watcher {a.watcher} | store_only {a.store_only} | action {prog["next"]} of {len(acts)} | {t.status()}')
            by = {x['id']: x for x in items}
            while prog['next'] < len(acts):
                if time.time() - T0 > a.hold_sec:
                    json.dump(prog, open(prog_p, 'w'), indent=1)
                    out(f'=== {CN.now()} | hold ends at action {prog["next"]} | {t.status()}')
                    sys.exit(75)
                kind, arg = acts[prog['next']]
                if kind == 'aside' or kind == 'fill':
                    text = arg if kind == 'aside' else filler(a.seed, prog['fillers'])
                    if kind == 'fill':
                        prog['fillers'] += 1
                    s0 = t.stretch
                    ans, k, c = t.message(text, kind='aside')
                    out(f'> /aside {text}\n{ans[:300]}')
                    if t.stretch != s0:
                        prog['notes'].append(f'a compaction fired at a filler inside the details (stretch {s0} -> {t.stretch})')
                    prog['since_detail'] += 1
                elif kind in ('told', 'ask'):
                    dd = by[arg]
                    text = dd['told'] if kind == 'told' else dd['asked']
                    s0 = t.stretch
                    ans, k, c = t.message(text)
                    if t.stretch != s0:
                        prog['notes'].append(f'a compaction fired at detail {arg} ({kind}): stretch {s0} -> {t.stretch}')
                    out(f'> {text}\n{ans[:300]}\n   [{"add-on of stretch " + str(k) if k else "plain"}; nearest {c:.2f}; stretch {t.stretch}]')
                    if kind == 'ask':
                        t.right(dd['value'])
                        t._save()
                        out(f'> /right {dd["value"]}')
                        dd_st = t.pending['stretch'] if t.pending else None
                        prog.setdefault('corrected_in_stretch', {})[str(arg)] = dd_st
                    prog['since_detail'] = 0
                elif kind == 'until_compaction':
                    if t.stretch > arg:
                        prog.setdefault('compactions', {})[str(arg)] = dict(fillers_after_details_before=prog.get('_before', None))
                        prog['next'] += 1
                        json.dump(prog, open(prog_p, 'w'), indent=1)
                        continue
                    if prog['since_detail'] > 300:
                        raise SystemExit('no compaction after 300 fillers')
                    text = filler(a.seed, prog['fillers'])
                    prog['fillers'] += 1
                    before = prog['since_detail']
                    s0 = t.stretch
                    ans, k, c = t.message(text, kind='aside')
                    out(f'> /aside {text}\n{ans[:200]}')
                    if t.stretch != s0:
                        prog['_before'] = before          # filler exchanges after the last detail when it fired
                        out(f'(compaction {s0} fired by itself after {before} filler exchanges following the last detail)')
                    prog['since_detail'] += 1
                    json.dump(prog, open(prog_p, 'w'), indent=1)
                    continue
                elif kind == 'questions':
                    if a.store_only:
                        out(f'=== {CN.now()} | store only: stop before the questions | {t.status()}')
                        break
                    ask_all(t, items, never, d, out, prog)
                prog['next'] += 1
                json.dump(prog, open(prog_p, 'w'), indent=1)
            out(f'=== {CN.now()} | arm {a.arm} done | {t.status()}')
        finally:
            body.close()
            st = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in body.stats.items()}
            out(f'=== {CN.now()} | engine stats ' + json.dumps(st))


def score(row, ans, values):
    """right = the planted value is in her answer; strict = right and no OTHER planted value is in it (fixed 20:16, before arm 1)."""
    others = [v for v in values if v != row['value'] and says(ans, v)]
    if row['form'] == 'never':
        row['invented'] = [v for v in values if says(ans, v)]
        row['right'] = row['strict'] = not row['invented']
    else:
        row['right'] = says(ans, row['value'])
        row['other_values'] = others
        row['strict'] = row['right'] and not others


def question_list(items, never):
    qs = []
    for x in items:
        qs.append(dict(id=x['id'], stretch=x['stretch'], form='same', text=x['asked'], value=x['value']))
        qs.append(dict(id=x['id'], stretch=x['stretch'], form='changed', text=x['changed'], value=x['value']))
    for x in never:
        qs.append(dict(id=x['id'], stretch=None, form='never', text=x['asked'], value=None))
    return qs


def ask_all(t, items, never, d, out, prog):
    rows_p = os.path.join(d, 'answers.jsonl')
    done = {(r['id'], r['form']) for r in map(json.loads, open(rows_p))} if os.path.exists(rows_p) else set()
    post_p = os.path.join(d, 'post_window.json')
    if not os.path.exists(post_p):
        values = [x['value'] for x in items]
        if t.summary and len(t.window) >= 2 and t.window[0]['content'] == t.task:
            summ_text, tail_msgs = t.window[1]['content'], t.window[2:]
        else:
            summ_text, tail_msgs = '', t.window
        tail_text = ' '.join(m['content'] for m in tail_msgs)
        json.dump(dict(window=t.window, fed=t.b.export(), stretch=t.stretch, planted_values_in_tail=[v for v in values if says(tail_text, v)],
                       planted_values_in_summary=[v for v in values if says(summ_text, v)]), open(post_p, 'w'), indent=1)
    post = json.load(open(post_p))
    out(f"(questions from the window after compaction {post['stretch'] - 1}: {len(post['window'])} messages; planted values in its "
        f"tail: {post['planted_values_in_tail']}; in her summary: {post['planted_values_in_summary']})")
    values = [x['value'] for x in items]
    for q in question_list(items, never):
        if (q['id'], q['form']) in done:
            continue
        t.window, t.pending = [dict(m) for m in post['window']], None
        t.b.restore(post['fed'])           # the same tokens she held after the 4th compaction, before every question
        s0 = t.stretch
        ans, k, c = t.message(q['text'], kind='asked')
        assert t.stretch == s0, 'a compaction fired during the questions'
        row = dict(q, answer=ans, woke=k, near=round(c, 3), from_disk=bool(t.last_from_store), clean_sec=t.last_clean)
        score(row, ans, values)
        with open(rows_p, 'a') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        out(f"> [{q['form']}] {q['text']}\n{ans[:200]}\n   [{'disk' if t.last_from_store else ('add-on ' + str(k) if k else 'plain')}; nearest {c:.2f}; right {row['right']}]")


def ask_nothing(body, items, never, d, out):
    rows_p = os.path.join(d, 'answers.jsonl')
    done = {(r['id'], r['form']) for r in map(json.loads, open(rows_p))} if os.path.exists(rows_p) else set()
    values = [x['value'] for x in items]
    for q in question_list(items, never):
        if (q['id'], q['form']) in done:
            continue
        ans = body.generate([{'role': 'user', 'content': q['text']}], max_new=320, scratch=True)
        row = dict(q, answer=ans, woke=None, near=None, from_disk=False)
        score(row, ans, values)
        with open(rows_p, 'a') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        out(f"> [{q['form']}] {q['text']}\n{ans[:200]}\n   [fresh window; right {row['right']}]")
    out(f'=== {CN.now()} | arm nothing done')


if __name__ == '__main__':
    main()
