"""TEN NIGHTS: THE REPORT (no model). On the 986, the sealed 553 and both pooled (per job, all its items of the two sets;
BOTH SETS ARE SEEN): plain, ALONE (each job under its own day's add-on), and every arm after nights 1, 2, 5, 10 (the jobs
met so far); OWN MOVE = ALONE - plain; KEPT SHARE = (arm - plain) / own move, counted only where |own move| >= 5.
THE LINE (the card): KEPT APART + THE WATCHER: median kept share over the counted jobs of days 1 and 2 >= 0.8 AND the
routed mean after night 10 within 3 points of 50.6 (986) / 51.2 (sealed). Routed = router 1's frozen vote
(rt_report.route) on the store of all ten days' check items, habit = the woken add-on's answer.
usage: tn_report.py  -> out/report.json"""
import json
import os

import numpy as np

import tn_common as N
import tn_watch as W

C, T = N.C, N.T
SETS = ('986', 'sealed')


def reads(name):
    p = os.path.join(N.RD, name + '.jsonl')
    return {r['id']: r for r in C.read_jsonl(p)} if os.path.exists(p) else {}


def main():
    items, _ = C.load_items()
    p = N.plan()
    day_of_job = {f: int(d) for d, js in p['days'].items() for f in js}
    jobs = sorted(day_of_job, key=lambda f: (day_of_job[f], f))
    ids = {s: N.set_ids(s) for s in SETS}
    P = {s: N.plain_rows(s) for s in SETS}
    A = {s: reads(f'alone_{s}') for s in SETS}
    full = {s: all(i in A[s] for i in ids[s]) for s in SETS}

    def pct(rows, s, f):
        js = [i for i in ids[s] if items[i]['fam'] == f] if s != 'pooled' else None
        if s == 'pooled':
            got = [(rows['986'].get(i) or rows['sealed'].get(i)) for x in SETS for i in ids[x] if items[i]['fam'] == f]
            if any(g is None for g in got) or not got:
                return None
            return 100.0 * sum(bool(g['right']) for g in got) / len(got)
        if not js or any(i not in rows[s] for i in js):
            return None
        return 100.0 * sum(bool(rows[s][i]['right']) for i in js) / len(js)

    rep = dict(written=C.now(), sets_are_seen=True, jobs_by_day={f: day_of_job[f] for f in jobs}, by_set={})
    arms = [('kept', 'kept'), ('stacked', 'stacked'), ('stacked_rev', 'stacked_rev'), ('replay', 'replay'),
            ('replay_rev', 'replay_rev'), ('sum', 'sum')]
    for s in SETS + ('pooled',):
        plain = {f: pct(P, s, f) for f in jobs}
        alone = {f: pct(A, s, f) for f in jobs}
        out_alone_mean = round(float(np.mean([v for v in alone.values() if v is not None])), 2) if all(alone[f] is not None for f in jobs if plain[f] is not None) else None
        move = {f: (alone[f] - plain[f]) if (alone[f] is not None and plain[f] is not None) else None for f in jobs}
        counted = [f for f in jobs if move[f] is not None and abs(move[f]) >= 5]
        out = dict(plain=plain, alone=alone, alone_mean=out_alone_mean,
                   plain_mean=round(float(np.mean([v for v in plain.values() if v is not None])), 2), own_move=move, counted=counted,
                   listed_not_counted=[f for f in jobs if move[f] is not None and abs(move[f]) < 5], arms={})
        for arm, _ in arms:
            for k in N.READ_NIGHTS:
                if arm == 'sum' and k != 10:
                    continue
                rd = {x: reads(f'{arm}_n{k}_{x}') for x in SETS}
                if not any(rd.values()):
                    continue
                o = N.order('stacked' if arm in ('kept', 'sum') else arm)
                met_days = o[:k]
                h = {f: pct(rd, s, f) for f in jobs if day_of_job[f] in met_days and (s != 'sealed' or any(items[i]['fam'] == f for i in ids['sealed']))}
                ks = {f: round((h[f] - plain[f]) / move[f], 2) for f in h if h[f] is not None and f in counted}
                first2 = [f for f in jobs if day_of_job[f] in o[:2] and f in ks]
                out['arms'][f'{arm}_n{k}'] = dict(habit=h, kept_share=ks,
                                                  median_kept_first_two_nights=(float(np.median([ks[f] for f in first2])) if first2 else None),
                                                  first_two_nights_jobs=first2,
                                                  median_kept_all_counted=(float(np.median(list(ks.values()))) if ks else None),
                                                  habit_mean=(round(float(np.mean([v for v in h.values() if v is not None])), 2)
                                                              if all(v is not None for v in h.values()) else None))
        rep['by_set'][s] = out
    # the line arm's routed mean after night 10 and the watcher's wake accuracy
    ch = reads('alone_check')
    if len(ch) == len(N.set_ids('check')):
        keep = N.R.OUT
        N.R.OUT = N.ROW150
        cp = T.plain_rows('check', items, N.R.load('caps.json'))
        N.R.OUT = keep
        store = W.store(10)
        for s in SETS:
            K = reads(f'kept_n10_{s}')
            if not all(i in K for i in ids[s]):
                continue
            r1 = T.route(ids[s], store, cp, ch)
            right = {i: bool((K[i] if r1[i]['arm'] == 'habit' else P[s][i])['right']) for i in ids[s]}
            fams = [f for f in jobs if any(items[i]['fam'] == f for i in ids[s])]
            m = T.fam_mean(right, ids[s], items, fams)[0]
            w = W.wake(ids[s], 10)
            acc = float(np.mean([w[i][0] == day_of_job[items[i]['fam']] for i in ids[s]]))
            rep['by_set'][s]['kept_routed_n10'] = dict(mean=m, target={'986': 50.6, 'sealed': 51.2}[s],
                                                      within_3=abs(m - {'986': 50.6, 'sealed': 51.2}[s]) <= 3,
                                                      share_to_habit=round(float(np.mean([r1[i]['arm'] == 'habit' for i in ids[s]])), 3),
                                                      wake_right_day=round(acc, 3), jobs=len(fams))
    # THE LINE, as measured, on each set and pooled
    for s in SETS + ('pooled',):
        a = rep['by_set'][s]['arms'].get('kept_n10')
        r = rep['by_set'][s].get('kept_routed_n10')
        if a:
            rep['by_set'][s]['LINE'] = dict(median_kept_days_1_2=a['median_kept_first_two_nights'], jobs=a['first_two_nights_jobs'],
                                            median_ok=(a['median_kept_first_two_nights'] or 0) >= 0.8,
                                            routed=(r or {}).get('mean'), routed_ok=(r or {}).get('within_3'))
    json.dump(rep, open(os.path.join(N.OUT, 'report.json'), 'w'), indent=1)
    for s in ('pooled',) + SETS:
        b = rep['by_set'][s]
        print(f'\n== {s}: counted jobs (own move >= 5 either way): {len(b["counted"])}; listed: {b["listed_not_counted"]}')
        print('  job'.ljust(36), 'day plain alone  move  ' + '  '.join(k for k in b['arms'] if k.endswith('_n10')))
        for f in jobs:
            row = [f"{b['arms'][k]['kept_share'].get(f, '-')!s:>6}" for k in b['arms'] if k.endswith('_n10')]
            pl, al, mv = b['plain'][f], b['alone'][f], b['own_move'][f]
            print('  ' + f[:33].ljust(34), str(day_of_job[f]).rjust(3), *(f'{x:5.1f}' if x is not None else '    -' for x in (pl, al, mv)), *row)
        for k, a in b['arms'].items():
            print(f'  {k}: median kept (first two nights {a["first_two_nights_jobs"]}) {a["median_kept_first_two_nights"]} | '
                  f'all counted {a["median_kept_all_counted"]} | habit mean {a["habit_mean"]}')
        if 'kept_routed_n10' in b:
            print('  KEPT routed after night 10:', b['kept_routed_n10'])
        if 'LINE' in b:
            print('  THE LINE:', b['LINE'])


if __name__ == '__main__':
    main()
