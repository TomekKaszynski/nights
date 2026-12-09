"""One body on the rented card (or anywhere): run with IV_MODEL, IV_OUT (that body's folder) and IV_SEG set.
  rows400 <cap>  : arms A and F on the seeded 400 items (out/body17_items.json) at that cap; writes row400_cap<cap>.json
  gatecmp        : the 0.6B path gate: the cap-320 rows here against the Mac's per-answer files (IV_REF folder)
No paths of the Mac in here; every file is under IV_OUT."""
import collections
import json
import os
import sys

import numpy as np

import iv_common as C


def sel_items():
    items, _ = C.load_items()
    ev = C.load_stream()
    sel = json.load(open(f'{C.OUT}/body17_items.json'))['events']
    return items, ev, sel


def summarize(rows, items, ev, sel):
    fam = lambda t: items[ev[t]['id']]['fam']
    by = collections.defaultdict(list)
    for t in sel:
        by[fam(t)].append(rows[t]['right'])
    right = sum(rows[t]['right'] for t in sel)
    return dict(mean=round(float(np.mean([100.0 * sum(v) / len(v) for v in by.values()])), 2), right=right, n=len(sel),
                cap_hits=sum(rows[t]['cap'] for t in sel), unread=sum(rows[t]['pred'] is None for t in sel),
                tokens_per_right=round(sum(rows[t]['ntok'] for t in sel) / max(1, right), 1),
                per_family={f: sum(v) for f, v in sorted(by.items())})


def rows400(cap):
    items, ev, sel = sel_items()
    out = dict(model=C.MODEL, cap=cap, written=C.now())
    for arm in ('A', 'F'):
        f = f'arm_{arm}400_cap{cap}.jsonl'
        C.run_texts(f, [(str(t), items[ev[t]['id']], C.user_cot(arm, items[ev[t]['id']], nshot=1)) for t in sel], max_new=cap)
        rows = {int(r['key']): r for r in C.read_rows(f)}
        out[arm] = summarize(rows, items, ev, sel)
    out['F_minus_A'] = round(out['F']['mean'] - out['A']['mean'], 2)
    out['cap_ok'] = all(out[a]['cap_hits'] <= 0.10 * len(sel) for a in ('A', 'F'))
    C.save_json(f'row400_cap{cap}.json', out)
    print(json.dumps({k: (v if not isinstance(v, dict) else {x: v[x] for x in ('mean', 'right', 'cap_hits', 'unread')})
                      for k, v in out.items()}))


def gatecmp():
    items, ev, sel = sel_items()
    ref = os.environ['IV_REF']
    out = dict(written=C.now())
    ok = True
    for arm in ('A', 'F'):
        here = {int(r['key']): r for r in C.read_rows(f'arm_{arm}400_cap320.jsonl')}
        mac = {}
        for l in open(os.path.join(ref, f'arm_{arm}.jsonl')):
            r = json.loads(l)
            mac[int(r['key'])] = r
        a, b = summarize(here, items, ev, sel), summarize(mac, items, ev, sel)
        same = sum(here[t]['pred'] == mac[t]['pred'] for t in sel)
        out[arm] = dict(box=a['mean'], mac=b['mean'], diff=round(a['mean'] - b['mean'], 2), same_answer=same, n=len(sel))
        ok = ok and abs(a['mean'] - b['mean']) <= 3
    out['passed'] = ok
    C.save_json('gate.json', out)
    print(json.dumps(out))
    sys.exit(0 if ok else 2)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'rows400':
        rows400(int(sys.argv[2]))
    elif cmd == 'gatecmp':
        gatecmp()
