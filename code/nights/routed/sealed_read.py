"""THE SEALED READ (ADDENDUM 5), router 1 and router 2 side by side, read ONCE. usage: sealed_read.py <row> (row = sealed;
'dose150' only as the path gate on the 986, where it must give the frozen numbers).
Router 1 = the frozen rule rt_report.route (5 nearest check items, ties plain), unchanged. Router 2 = router2.decide with
the chosen vote (router2.CHOSEN) and the silence (a'). The answers are the row's: fresh_plain<cap>.jsonl and
fresh_habit.jsonl (the sealed row lists the sealed items under the frozen code's name 'fresh.json').
WHY A NEW REPORT (the forced change, said in RESULT): the frozen rt_report.py averages over the 20 read jobs of the
stage-0 list, and penguins_in_a_table has no sealed item (it had none left), so it would fail on an empty job; this
script averages over the jobs that have items and is otherwise the frozen report's arithmetic (fam_mean, the seeded
random router random.Random(1120), its 1,000-seed mean with seeds 10,000+).
THE LINES (ADDENDUM 5): routed - plain >= 10 AND routed - random >= 5 AND routed >= habit always AND never-met jobs
(the seven-object items) routed >= plain - 2 (of 100). HOW IT IS TOLD: (iii) routed - plain < 10; else (ii) if the
habit always - plain >= 10 and routed - habit < 2; else (i) if all four hold; else 'not (i): <clause> fails'."""
import collections
import json
import os
import random
import sys

import numpy as np

import rt_common as R
import rt_report as T
import router2 as Q

C = R.C
MAIN = R.OUT


def main():
    row = sys.argv[1]
    items, _ = C.load_items()
    R.OUT = Q.ROWDIRS[row]
    fr = R.load('fresh.json')
    P = T.plain_rows('fresh', items, R.load('caps.json'))
    H = T.habit_rows('fresh')
    cf = Q.conf_of('fresh_habit')
    split = R.load('split.json')
    R.OUT = MAIN
    fams = [f for f in fr['read_families'] if fr['fresh'][f]]
    ids = [i for f in fams for i in fr['fresh'][f]]
    sids = [i for f in fr['sibling_families'] for i in fr['fresh'][f]]
    allids = ids + sids
    assert all(i in P and i in H for i in allids), 'incomplete answer files'
    st = Q.load_store(row)
    # router 1, the frozen rule
    R.OUT = Q.ROWDIRS[row]
    cp, ch = T.plain_rows('check', items, R.load('caps.json')), T.habit_rows('check')
    R.OUT = MAIN
    r1 = T.route(allids, st['ids'], cp, ch)
    go1 = {i: r1[i]['arm'] == 'habit' for i in allids}
    # router 2, the chosen vote with the silence (a')
    pos, Z = R.watcher()
    conf_t = np.array([cf[i] for i in allids]) if cf else None
    prm = Q.params_for(Q.CHOSEN, st)
    g2, sil = Q.decide(Q.CHOSEN, Z[[pos[i] for i in allids]], conf_t, st, prm)
    go2 = dict(zip(allids, g2))
    life = split['night'] + split['check']
    common = {f: collections.Counter(items[i]['target'] for i in life if items[i]['fam'] == f).most_common(1)[0][0] for f in fams}
    rp = {i: bool(P[i]['right']) for i in allids}
    rh = {i: bool(H[i]['right']) for i in allids}
    arms = {'plain': rp, 'habit always': rh,
            'ROUTER 1': {i: rh[i] if go1[i] else rp[i] for i in allids},
            'ROUTER 2': {i: rh[i] if go2[i] else rp[i] for i in allids},
            'most common lived answer': {i: items[i]['target'] == common.get(items[i]['fam']) for i in ids},
            'best per item (never a result)': {i: rp[i] or rh[i] for i in allids}}
    ntok = {'plain': {i: P[i]['ntok'] for i in allids}, 'habit always': {i: H[i]['ntok'] for i in allids}}
    ntok['ROUTER 1'] = {i: (H[i] if go1[i] else P[i])['ntok'] for i in allids}
    ntok['ROUTER 2'] = {i: (H[i] if go2[i] else P[i])['ntok'] for i in allids}
    rep = dict(row=row, written=C.now(), n_read=len(ids), n_never_met=len(sids), jobs=len(fams), chosen=Q.CHOSEN, params=prm,
               silence="(a') the 5 nearest check items not all of one job", arms={})
    for a, r in arms.items():
        m, per = T.fam_mean(r, ids, items, fams)
        rep['arms'][a] = dict(mean=m, pooled=sum(r[i] for i in ids), per_job={f: per[f]['pct'] for f in fams})
        if a in ntok:
            rt_ = sum(r[i] for i in ids)
            rep['arms'][a]['words_per_right_answer'] = round(sum(ntok[a][i] for i in ids) / rt_, 1) if rt_ else None
    pp, hh = rep['arms']['plain']['per_job'], rep['arms']['habit always']['per_job']
    rep['ceiling_per_job'] = round(float(np.mean([max(pp[f], hh[f]) for f in fams])), 2)
    one = [i for i in ids if rp[i] != rh[i]]
    M = {a: rep['arms'][a]['mean'] for a in rep['arms']}
    for name, go in (('ROUTER 1', go1), ('ROUTER 2', go2)):
        n_h = sum(go[i] for i in ids)
        pick = set(random.Random(R.SEED).sample(ids, n_h))
        rnd = T.fam_mean({i: rh[i] if i in pick else rp[i] for i in ids}, ids, items, fams)[0]
        rs = [T.fam_mean({i: rh[i] if i in pk else rp[i] for i in ids}, ids, items, fams)[0]
              for pk in (set(random.Random(10_000 + s).sample(ids, n_h)) for s in range(1000))]
        nm_r, nm_p = sum(arms[name][i] for i in sids), sum(rp[i] for i in sids)
        d = dict(plain=round(M[name] - M['plain'], 2), random=round(M[name] - rnd, 2), random_seed_mean=round(M[name] - float(np.mean(rs)), 2),
                 habit=round(M[name] - M['habit always'], 2), never_met=f'{nm_r} vs plain {nm_p} of {len(sids)}')
        cl = dict(plus10=d['plain'] >= 10, random5=d['random'] >= 5, not_below_habit=d['habit'] >= 0,
                  never_met_within_2=(nm_r >= nm_p - 2 * len(sids) / 100) if sids else None)
        if d['plain'] < 10:
            out = '(iii) between, as measured'
        elif M['habit always'] - M['plain'] >= 10 and d['habit'] < 2:
            out = "(ii) the night does it (the standard recipe); the watcher's part at this dose is protection"
        elif all(v for v in cl.values() if v is not None):
            out = '(i) all hold'
        else:
            out = 'not (i): ' + ', '.join(k for k, v in cl.items() if v is False) + ' fails'
        rep[name] = dict(over=d, clauses=cl, outcome=out, random_arm=rnd, random_seed_mean=round(float(np.mean(rs)), 2),
                         share_to_habit=round(n_h / len(ids), 3), exactly_one_arm_right=len(one),
                         took_the_right_one=sum(go[i] == rh[i] for i in one),
                         never_met_share_to_habit=round(float(np.mean([go[i] for i in sids])), 3) if sids else None)
    rep['router2_silent'] = dict(read=int(sum(sil[:len(ids)])), never_met=int(sum(sil[len(ids):])))
    rep['never_met'] = {a: sum(arms[a][i] for i in sids) for a in ('plain', 'habit always', 'ROUTER 1', 'ROUTER 2')}
    out_p = os.path.join(Q.ROWDIRS[row], 'SEALED_READ.json' if row == 'sealed' else 'sealed_read_gate.json')
    json.dump(rep, open(out_p, 'w'), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print(json.dumps({a: dict(mean=v['mean'], pooled=v['pooled'], wpr=v.get('words_per_right_answer')) for a, v in rep['arms'].items()}))
    print('ceiling per job', rep['ceiling_per_job'], '| never-met', rep['never_met'], '| router 2 silent', rep['router2_silent'])
    for name in ('ROUTER 1', 'ROUTER 2'):
        print(name, json.dumps(rep[name], default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    print('job'.ljust(36), 'plain habit  R1    R2   cmn  best')
    for f in fams:
        print(f[:35].ljust(36), *[f"{rep['arms'][a]['per_job'][f]:5.1f}" for a in ('plain', 'habit always', 'ROUTER 1', 'ROUTER 2',
                                                                                    'most common lived answer', 'best per item (never a result)')])


if __name__ == '__main__':
    main()
