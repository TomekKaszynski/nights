"""TEN NIGHTS: THE HABIT'S ANSWERS (the routed test's habit read: the same chain-of-thought prompt as plain, the add-on
on, bfloat16, greedy, cap 320, the sibling's reader). Resumable (one JSON line per item).
usage: tn_read.py alone <986|sealed|check>        each item under ITS OWN day's ALONE add-on
       tn_read.py <arm> <k> <986|sealed>         stacked / stacked_rev / replay / replay_rev after night k; kept (the
                                                  woken add-on, store of days 1..k); sum (k = 10, the rank-160 sum)
After nights 1, 2 and 5 only the jobs met so far are read (a kept share exists only for them); after night 10 all."""
import json
import os
import sys
import time

import tn_common as N
import tn_watch as W

C = N.C
sys.path.insert(0, os.path.dirname(N.ROUTED))
import lora  # noqa: E402


def plan_read(argv):
    p = N.plan()
    items, _ = C.load_items()
    day_of_job = {f: int(d) for d, js in p['days'].items() for f in js}
    if argv[0] == 'alone':
        set_name = argv[1]
        ids = N.set_ids(set_name)
        name = f'alone_{set_name}'
        return name, {i: N.adapter('alone', day=day_of_job[items[i]['fam']]) for i in ids}, 16
    arm, k, set_name = argv[0], int(argv[1]), argv[2]
    met = N.jobs_met('stacked' if arm in ('kept', 'sum') else arm, k)
    ids = N.set_ids(set_name, jobs=set(met))
    name = f'{arm}_n{k}_{set_name}'
    if arm == 'kept':
        w = W.wake(ids, k)
        return name, {i: N.adapter('alone', day=w[i][0]) for i in ids}, 16
    if arm == 'sum':
        assert k == 10
        return name, {i: N.adapter('sum') for i in ids}, 160
    return name, {i: N.adapter(arm, k=k) for i in ids}, 16


def main():
    name, which, rank = plan_read(sys.argv[1:])
    path = os.path.join(N.RD, name + '.jsonl')
    done = {r['id'] for r in C.read_jsonl(path)}
    todo = {i: a for i, a in which.items() if i not in done}
    if '--left' in sys.argv:
        print(len(todo))
        return
    if not todo:
        print('nothing to do', name, flush=True)
        return
    for a in set(todo.values()):
        assert os.path.exists(a), ('missing add-on', a)
    items, _ = C.load_items()
    tok, mdl = C.model('bf16')
    lora.wrap(mdl, r=rank, alpha=2 * rank)
    mdl.eval()
    t0 = time.time()
    for a in sorted(set(todo.values())):
        N.load_into(mdl, a)
        ids = [i for i, x in todo.items() if x == a]
        for s in range(0, len(ids), 128):
            part = ids[s:s + 128]
            seqs = [tok(C.chat(tok, C.user_cot_A(items[i])), add_special_tokens=False)['input_ids'] for i in part]
            res = C.generate_ids(seqs, max_new=N.R.CAP, stop_newline=False)
            with open(path, 'a') as fh:
                for i, (o, n, sec) in zip(part, res):
                    pr = C.extract_cot(o, items[i])
                    fh.write(json.dumps(dict(id=i, adapter=os.path.basename(a), out=o, ntok=n, cap=n >= N.R.CAP, pred=pr,
                                             right=C.is_right(pr, items[i]))) + '\n')
        print(name, os.path.basename(a), len(ids), round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
