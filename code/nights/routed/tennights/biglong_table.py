"""THE CONTROL'S READ (numbers only, on the Mac): ONE BIG LONG NIGHT (6,966 steps) against THE TEN LONG NIGHTS kept
apart + the watcher, on the 986 and the sealed set: habit-only and routed (the frozen router 1, each arm as its own
frozen read ran it: the big night's on the split's 604 check items with its own check habit answers, as sealed_read.py
/ card_bigroute.py; the ten nights' on the store of the ten days with each day's ALONE answers, as tn_report.py), per
job, and the day-1 and day-2 jobs' kept share for both (own move = the ten long nights' ALONE - plain, counted where
|own move| >= 5). plain = the Mac's saved answers in every row.
usage: biglong_table.py <dir with check_habit.jsonl, fresh_habit_986.jsonl, fresh_habit_sealed.jsonl> [--dry]
--dry: the dir holds the ONE BIG NIGHT's (604 steps) own answers; the routed rows must give 50.60 / 51.16 (path gate)."""
import json
import os
import sys

import numpy as np

TN = os.path.dirname(os.path.abspath(__file__))   # release: this file sits in tennights/ (the lab's was in tennights/pc/)
ROUTED = os.path.dirname(TN)
sys.path.insert(0, ROUTED)
sys.path.insert(0, TN)
import rt_common as R  # noqa: E402
import rt_report as T  # noqa: E402
import router2 as Q  # noqa: E402
import tn_common as N  # noqa: E402
import tn_watch as W  # noqa: E402

C = R.C
HOME = os.path.join(N.DROUTED, 'tennights')          # release: under the data root
LONG = os.path.join(HOME, 'out_long')
N.OUT, N.AD, N.RD = LONG, os.path.join(LONG, 'adapters'), os.path.join(LONG, 'reads')
ROW = {'986': 'dose150', 'sealed': 'sealed'}


def rd(p):
    return {r['id']: r for r in C.read_jsonl(p)}


def main():
    src = sys.argv[1]
    dry = '--dry' in sys.argv
    items, _ = C.load_items()
    rep = json.load(open(os.path.join(LONG, 'report.json')))
    day_of_job = rep['jobs_by_day']
    ch_big = rd(os.path.join(src, 'check_habit.jsonl'))
    alone_check = rd(os.path.join(LONG, 'reads', 'alone_check.jsonl'))
    out = {}
    for s in ('986', 'sealed'):
        MAIN = R.OUT
        R.OUT = Q.ROWDIRS[ROW[s]]
        fr = R.load('fresh.json')
        P = T.plain_rows('fresh', items, R.load('caps.json'))
        R.OUT = MAIN
        st = Q.load_store(ROW[s])
        R.OUT = N.ROW150
        cp = T.plain_rows('check', items, R.load('caps.json'))
        R.OUT = MAIN
        fams = [f for f in fr['read_families'] if fr['fresh'][f]]
        ids = [i for f in fams for i in fr['fresh'][f]]
        Hb = rd(os.path.join(src, f'fresh_habit_{s}.jsonl'))
        K = rd(os.path.join(LONG, 'reads', f'kept_n10_{s}.jsonl'))
        assert all(i in P and i in Hb and i in K for i in ids) and all(i in ch_big for i in st['ids']), 'incomplete answer files'
        rb = T.route(ids, st['ids'], cp, ch_big)
        rt = T.route(ids, W.store(10), cp, alone_check)
        arms = {'plain': {i: bool(P[i]['right']) for i in ids},
                'big long, habit only': {i: bool(Hb[i]['right']) for i in ids},
                'big long, ROUTED': {i: bool((Hb[i] if rb[i]['arm'] == 'habit' else P[i])['right']) for i in ids},
                'ten long, habit under the watcher': {i: bool(K[i]['right']) for i in ids},
                'ten long, ROUTED': {i: bool((K[i] if rt[i]['arm'] == 'habit' else P[i])['right']) for i in ids}}
        res = {'n': len(ids), 'jobs': len(fams), 'means': {}, 'per_job': {}}
        for a, r in arms.items():
            m, per = T.fam_mean(r, ids, items, fams)
            res['means'][a] = m
            for f in fams:
                res['per_job'].setdefault(f, {'day': day_of_job[f]})[a] = per[f]['pct']
        res['share_to_habit'] = {'big long': round(float(np.mean([rb[i]['arm'] == 'habit' for i in ids])), 3),
                                 'ten long': round(float(np.mean([rt[i]['arm'] == 'habit' for i in ids])), 3)}
        m = res['means']
        res['ten long routed minus big long routed'] = round(m['ten long, ROUTED'] - m['big long, ROUTED'], 2)
        res['PASS LINE within 3 (either direction)'] = abs(res['ten long routed minus big long routed']) <= 3
        d = {f: v['ten long, ROUTED'] - v['big long, ROUTED'] for f, v in res['per_job'].items()}
        dh = {f: v['ten long, habit under the watcher'] - v['big long, habit only'] for f, v in res['per_job'].items()}
        res['per_job spread, routed (ten - big)'] = dict(mean_abs=round(float(np.mean(np.abs(list(d.values())))), 2),
                                                          ten_better=sum(v > 0 for v in d.values()), big_better=sum(v < 0 for v in d.values()),
                                                          tied=sum(v == 0 for v in d.values()), largest=sorted(d.items(), key=lambda kv: -abs(kv[1]))[:5])
        res['per_job spread, habit (ten - big)'] = dict(mean_abs=round(float(np.mean(np.abs(list(dh.values())))), 2),
                                                         ten_better=sum(v > 0 for v in dh.values()), big_better=sum(v < 0 for v in dh.values()),
                                                         largest=sorted(dh.items(), key=lambda kv: -abs(kv[1]))[:5])
        b = rep['by_set'][s]
        ks = {}
        for f in fams:
            if day_of_job[f] in (1, 2) and f in b['counted']:
                mv = b['own_move'][f]
                pl = b['plain'][f]
                ks[f] = dict(own_move=round(mv, 1), big_long=round((res['per_job'][f]['big long, habit only'] - pl) / mv, 2),
                             ten_long=round((res['per_job'][f]['ten long, habit under the watcher'] - pl) / mv, 2))
        res['kept share, day-1 and day-2 jobs'] = ks
        res['kept share median, days 1-2'] = {a: (float(np.median([v[a] for v in ks.values()])) if ks else None) for a in ('big_long', 'ten_long')}
        if dry:
            res['path_gate'] = 'PASS' if abs(m['big long, ROUTED'] - {'986': 50.60, 'sealed': 51.16}[s]) < 0.006 and \
                abs(m['ten long, ROUTED'] - {'986': 54.80, 'sealed': 55.35}[s]) < 0.006 else 'FAIL'
        out[s] = res
    if not dry:
        json.dump(out, open(os.path.join(HOME, 'biglong_table.json'), 'w'), indent=1)
    for s in ('986', 'sealed'):
        r = out[s]
        print(f'\n== {s} ({r["jobs"]} jobs, {r["n"]} items)')
        for a, v in r['means'].items():
            print(f'  {a}: {v}')
        for k in ('share_to_habit', 'ten long routed minus big long routed', 'PASS LINE within 3 (either direction)', 'per_job spread, routed (ten - big)',
                  'per_job spread, habit (ten - big)', 'kept share, day-1 and day-2 jobs', 'kept share median, days 1-2', 'path_gate'):
            if k in r:
                print(f'  {k}: {r[k]}')
        print('  job'.ljust(40), 'day plain  big:habit routed  ten:habit routed')
        for f, v in sorted(r['per_job'].items(), key=lambda kv: (kv[1]['day'], kv[0])):
            print('  ' + f[:38].ljust(38), str(v['day']).rjust(3), f"{v['plain']:5.1f}   {v['big long, habit only']:5.1f}  {v['big long, ROUTED']:5.1f}    "
                  f"{v['ten long, habit under the watcher']:5.1f}  {v['ten long, ROUTED']:5.1f}")


if __name__ == '__main__':
    main()
