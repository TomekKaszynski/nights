"""Her answers on a set of items, resumable (one JSON line per item, written every chunk).
usage: run_rt.py <plain|habit> <set: check|rehearsal|fresh> <out name> [--cap N] [--fams a,b] [--max N]
plain = the sibling's A prompt (chain of thought), bfloat16, greedy, cap N; habit = the same prompt + the night's add-on
(out/night_800.pt), cap 320. The CoT reader is the sibling's (copied). --fams: only these families of the set."""
import argparse
import json
import os
import sys
import time

import rt_common as R

C = R.C
sys.path.insert(0, os.path.dirname(R.HERE))


def set_ids(name):
    if name == 'check':
        return R.load('split.json')['check']
    if name == 'rehearsal':
        return [e['id'] for e in C.load_stream() if e['role'] == 'read' and e['half'] == 2]
    if name == 'fresh':
        fr = R.load('fresh.json')
        return [i for f in fr['read_families'] + fr['sibling_families'] for i in fr['fresh'][f]]
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('arm')
    ap.add_argument('set')
    ap.add_argument('name')
    ap.add_argument('--cap', type=int, default=R.CAP)
    ap.add_argument('--fams', default=None)
    ap.add_argument('--max', type=int, default=100000)
    ap.add_argument('--chunk', type=int, default=128)
    ap.add_argument('--left', action='store_true')
    a = ap.parse_args()
    items, _ = C.load_items()
    ids = set_ids(a.set)
    if a.fams:
        keep = set(a.fams.split(','))
        ids = [i for i in ids if items[i]['fam'] in keep]
    path = os.path.join(R.OUT, a.name + '.jsonl')
    done = {r['id'] for r in C.read_jsonl(path)}
    todo = [i for i in ids if i not in done][:a.max]
    if a.left:          # no model: how many are left
        print(len(todo))
        return
    if not todo:
        print('nothing to do', a.name, flush=True)
        return
    tok, mdl = C.model('bf16')
    if a.arm == 'habit':
        import lora
        lora.attach(mdl, os.path.join(R.OUT, 'night_800.pt'))
    t0 = time.time()
    for s in range(0, len(todo), a.chunk):
        part = todo[s:s + a.chunk]
        seqs = [tok(C.chat(tok, C.user_cot_A(items[i])), add_special_tokens=False)['input_ids'] for i in part]
        res = C.generate_ids(seqs, max_new=a.cap, stop_newline=False)
        with open(path, 'a') as f:
            for i, (o, n, sec) in zip(part, res):
                it = items[i]
                p = C.extract_cot(o, it)
                f.write(json.dumps(dict(id=i, out=o, ntok=n, cap=n >= a.cap, cap_used=a.cap, pred=p,
                                        right=C.is_right(p, it), sec=round(sec, 4))) + '\n')
        print(a.name, s + len(part), '/', len(todo), round(time.time() - t0, 1), 's', C.now(), flush=True)


if __name__ == '__main__':
    main()
