"""THE ROUTER and THE REPORT, one code path for the rehearsal and the read. usage: rt_report.py rehearsal|fresh [--gates]
THE ROUTER (no family labels): her watcher state for the item (the sibling's layer-14 state, centred, unit), the K=5
nearest morning-check items by cosine (ties broken by the check list's order); the habit if the habit was right on
MORE of them than plain was; otherwise (ties included) plain.
ARMS: plain | habit (the add-on on everywhere) | ROUTED | random (the same NUMBER of items sent to the habit, a seeded
random subset, seed 1120; the mean over 1,000 seeds printed beside) | the most common lived answer of the family (from
the lived first half only) | the ceiling (per family the better of plain and habit; never a result).
PASS LINE (the card): ROUTED - plain >= 10 (mean over the 20 read families) AND ROUTED - random >= 5 AND ROUTED >=
habit -> MET; ROUTED - plain < 3 -> UNDER 3; else BETWEEN (N points, of a ceiling of M on the same items)."""
import collections
import difflib
import json
import os
import random
import sys

import numpy as np

import rt_common as R

C = R.C


def plain_rows(set_name, items, caps):
    """id -> plain answer row, each item at its family's cap (R.fam_cap). At cap 320: the rehearsal and the check use
    the sibling's arm A (the check: mine instead if the generator check said so, out/plain_source.json); the fresh set
    uses mine. At a raised cap: my own <set>_plain<cap>.jsonl. --no640: the sibling's arm A everywhere (a gate only)."""
    if set_name == 'fresh':
        ids = run_ids('fresh')
    elif set_name == 'rehearsal':
        ids = [e['id'] for e in C.load_stream() if e['role'] == 'read' and e['half'] == 2]
    else:
        ids = R.load('split.json')['check']
    src = json.load(open(os.path.join(R.OUT, 'plain_source.json')))['check_plain']
    files = {}
    rows = {}
    for i in ids:
        cap = R.fam_cap(items[i]['fam'])
        if '--no640' in sys.argv and set_name != 'fresh':
            cap = 320
        if cap == 320 and (set_name == 'rehearsal' or (set_name == 'check' and src == 'sibling_arm_A')):
            name = 'SIBLING_ARM_A'
        elif cap == 320 and set_name == 'check':
            name = 'check_plain_mine320'
        else:
            name = f'{set_name}_plain{cap}'
        if name not in files:
            files[name] = R.sib_plain() if name == 'SIBLING_ARM_A' else {r['id']: r for r in R.read_jsonl(name + '.jsonl')}
        if i in files[name]:
            rows[i] = files[name][i]
    return rows


def run_ids(set_name):
    fr = R.load('fresh.json')
    return [i for f in fr['read_families'] + fr['sibling_families'] for i in fr['fresh'][f]]


def habit_rows(set_name):
    return {r['id']: r for r in R.read_jsonl(f'{set_name}_habit.jsonl')}


def route(target_ids, check_ids, check_plain, check_habit, k=R.K_NEIGH):
    pos, Z = R.watcher()
    Zc = Z[[pos[i] for i in check_ids]]
    out = {}
    for i in target_ids:
        cs = Zc @ Z[pos[i]]
        nn = np.argsort(-cs, kind='stable')[:k]
        h = sum(bool(check_habit[check_ids[j]]['right']) for j in nn)
        p = sum(bool(check_plain[check_ids[j]]['right']) for j in nn)
        out[i] = dict(arm='habit' if h > p else 'plain', habit_right_nn=h, plain_right_nn=p,
                      nn=[dict(id=check_ids[j], cos=round(float(cs[j]), 4), plain=bool(check_plain[check_ids[j]]['right']),
                               habit=bool(check_habit[check_ids[j]]['right'])) for j in nn])
    return out


def fam_mean(right, ids, items, fams):
    by = collections.defaultdict(list)
    for i in ids:
        by[items[i]['fam']].append(bool(right[i]))
    per = {f: dict(right=sum(v), n=len(v), pct=round(100.0 * sum(v) / len(v), 1)) for f, v in by.items()}
    return round(float(np.mean([per[f]['pct'] for f in fams])), 2), per


def main():
    set_name = sys.argv[1]
    items, _ = C.load_items()
    caps = R.load('caps.json')
    split = R.load('split.json')
    stage0 = json.load(open(os.path.join(C.IV_OUT, 'stage0.json')))
    read_fams, sib_fams = sorted(stage0['read']), sorted(stage0['sib_held'])
    check_ids = split['check']
    cp, ch = plain_rows('check', items, caps), habit_rows('check')
    assert all(i in cp and i in ch for i in check_ids)
    P, H = plain_rows(set_name, items, caps), habit_rows(set_name)
    if set_name == 'fresh':
        fr = R.load('fresh.json')
        ids = [i for f in read_fams for i in fr['fresh'][f]]
        sib_ids = [i for f in sib_fams for i in fr['fresh'][f]]
    else:
        ids = [e['id'] for e in C.load_stream() if e['role'] == 'read' and e['half'] == 2]
        sib_ids = []
    assert all(i in P and i in H for i in ids + sib_ids), 'incomplete answer files'
    rt = route(ids + sib_ids, check_ids, cp, ch)
    # the most common lived answer (the lived first half only)
    lived = [e['id'] for e in C.load_stream() if e['role'] == 'read' and e['half'] == 1]
    common = {}
    for f in read_fams:
        c = collections.Counter(items[i]['target'] for i in lived if items[i]['fam'] == f)
        common[f] = c.most_common(1)[0][0]
    arms = {}
    arms['plain'] = {i: P[i] for i in ids + sib_ids}
    arms['habit'] = {i: H[i] for i in ids + sib_ids}
    arms['ROUTED'] = {i: (H[i] if rt[i]['arm'] == 'habit' else P[i]) for i in ids + sib_ids}
    n_h = sum(rt[i]['arm'] == 'habit' for i in ids)
    pick = set(random.Random(R.SEED).sample(ids, n_h))
    arms['random'] = {i: (H[i] if i in pick else P[i]) for i in ids}
    right = {a: {i: bool(r['right']) for i, r in v.items()} for a, v in arms.items()}
    right['most common lived answer'] = {i: items[i]['target'] == common[items[i]['fam']] for i in ids}
    rep = dict(set=set_name, written=C.now(), n=len(ids), n_sibling=len(sib_ids), arms={})
    for a in ('plain', 'habit', 'ROUTED', 'random', 'most common lived answer'):
        m, per = fam_mean(right[a], ids, items, read_fams)
        rep['arms'][a] = dict(mean=m, pooled=sum(right[a][i] for i in ids), per_family=per)
    # the random router over many seeds
    rnd = []
    for s in range(1000):
        pk = set(random.Random(10_000 + s).sample(ids, n_h))
        rr = {i: bool((H[i] if i in pk else P[i])['right']) for i in ids}
        rnd.append(fam_mean(rr, ids, items, read_fams)[0])
    rep['random_over_1000_seeds'] = dict(mean=round(float(np.mean(rnd)), 2), sd=round(float(np.std(rnd)), 2),
                                         q05=round(float(np.quantile(rnd, 0.05)), 2), q95=round(float(np.quantile(rnd, 0.95)), 2))
    # the ceiling (per family the better of plain and habit)
    pp, hh = rep['arms']['plain']['per_family'], rep['arms']['habit']['per_family']
    ceil = {f: max(pp[f]['pct'], hh[f]['pct']) for f in read_fams}
    rep['ceiling_never_a_result'] = dict(mean=round(float(np.mean(list(ceil.values()))), 2), per_family=ceil,
                                         better_arm={f: ('habit' if hh[f]['pct'] > pp[f]['pct'] else 'plain') for f in read_fams})
    M = {a: rep['arms'][a]['mean'] for a in rep['arms']}
    d_plain, d_rand, d_habit = M['ROUTED'] - M['plain'], M['ROUTED'] - M['random'], M['ROUTED'] - M['habit']
    verdict = 'MET' if (d_plain >= 10 and d_rand >= 5 and d_habit >= 0) else ('UNDER 3' if d_plain < 3 else 'BETWEEN')
    rep['pass_line'] = dict(ROUTED_minus_plain=round(d_plain, 2), ROUTED_minus_random=round(d_rand, 2),
                            ROUTED_minus_habit=round(d_habit, 2), verdict=verdict,
                            ceiling_minus_plain=round(rep['ceiling_never_a_result']['mean'] - M['plain'], 2))
    # words written per right answer, share to the habit, did the router pick the better arm
    for a in ('plain', 'habit', 'ROUTED', 'random'):
        tok = sum(arms[a][i]['ntok'] for i in ids)
        rt_ = sum(right[a][i] for i in ids)
        rep['arms'][a]['words_written'] = tok
        rep['arms'][a]['words_per_right_answer'] = round(tok / rt_, 1) if rt_ else None
        rep['arms'][a]['cap_hits'] = sum(bool(arms[a][i].get('cap')) for i in ids)
        rep['arms'][a]['unreadable'] = sum(arms[a][i]['pred'] is None for i in ids)
    one = [i for i in ids if bool(P[i]['right']) != bool(H[i]['right'])]
    rep['router'] = dict(share_to_habit=round(n_h / len(ids), 3), n_to_habit=n_h,
                         items_where_exactly_one_arm_right=len(one),
                         router_picked_the_right_one=sum((rt[i]['arm'] == 'habit') == bool(H[i]['right']) for i in one),
                         share_to_habit_per_family={f: round(np.mean([rt[i]['arm'] == 'habit' for i in ids if items[i]['fam'] == f]), 2)
                                                    for f in read_fams},
                         neighbours_same_family_share=round(float(np.mean([items[n['id']]['fam'] == items[i]['fam']
                                                                            for i in ids for n in rt[i]['nn']])), 3))
    if sib_ids:
        rep['seven_object_siblings'] = {a: {f: sum(right[a][i] for i in sib_ids if items[i]['fam'] == f) for f in sib_fams}
                                        for a in ('plain', 'habit', 'ROUTED')}
        rep['seven_object_siblings']['n'] = {f: sum(items[i]['fam'] == f for i in sib_ids) for f in sib_fams}
        rep['seven_object_siblings']['share_to_habit'] = round(np.mean([rt[i]['arm'] == 'habit' for i in sib_ids]), 3)
    # cap hits of plain per family (the 10% rule)
    rep['plain_cap_hits_per_family'] = {f: f"{sum(bool(P[i].get('cap')) for i in ids + sib_ids if items[i]['fam'] == f)}/"
                                           f"{sum(items[i]['fam'] == f for i in ids + sib_ids)} (cap {P[[i for i in ids + sib_ids if items[i]['fam'] == f][0]].get('cap_used', 320)})"
                                        for f in read_fams + (sib_fams if sib_ids else [])}
    if '--gates' in sys.argv:   # rehearsal gates: route everything to one arm
        allp = {i: bool(P[i]['right']) for i in ids}
        allh = {i: bool(H[i]['right']) for i in ids}
        rep['gates'] = dict(all_to_plain=fam_mean(allp, ids, items, read_fams)[0], plain_arm=M['plain'],
                            all_to_habit=fam_mean(allh, ids, items, read_fams)[0], habit_arm=M['habit'])
    if set_name == 'fresh':
        near, same_ans = [], 0
        for i in ids:
            q = items[i]['input']
            hit = None
            for t in split['night']:
                if items[t]['fam'] != items[i]['fam']:
                    continue
                sm = difflib.SequenceMatcher(None, q, items[t]['input'])
                if sm.real_quick_ratio() >= 0.9 and sm.quick_ratio() >= 0.9 and sm.ratio() >= 0.9:
                    hit = t
                    break
            near.append(hit is not None)
            same_ans += hit is not None and items[hit]['target'] == items[i]['target']
        nc = [i for i, b in zip(ids, near) if b]
        rest = [i for i, b in zip(ids, near) if not b]
        rep['near_copies_of_night_items'] = dict(n=len(nc), first_copy_shares_the_answer=int(same_ans),
                                                 rule='difflib ratio >= 0.9 to a night item of the same family',
                                                 rest={a: R.C.pct(sum(right[a][i] for i in rest), len(rest)) for a in ('plain', 'habit', 'ROUTED')},
                                                 copies={a: R.C.pct(sum(right[a][i] for i in nc), len(nc)) for a in ('plain', 'habit', 'ROUTED')})
        # 20 exchanges from the routed arm, one per family, seeded
        rng = random.Random(R.SEED)
        lines = []
        for f in read_fams:
            i = rng.choice([x for x in ids if items[x]['fam'] == f])
            r = rt[i]
            ans = arms['ROUTED'][i]['out']
            ans = ans if len(ans) < 700 else ans[:300] + ' [...] ' + ans[-300:]
            nn = '; '.join(f"{n['id']} (cos {n['cos']}: plain {'right' if n['plain'] else 'wrong'}, habit {'right' if n['habit'] else 'wrong'})" for n in r['nn'])
            lines.append(f"### {f} ({i})\nITEM:\n{items[i]['input']}\n\nROUTED TO: {r['arm'].upper()} (of her 5 nearest morning-check items "
                         f"the habit was right on {r['habit_right_nn']}, plain on {r['plain_right_nn']})\nTHE 5 NEIGHBOURS: {nn}\n"
                         f"HER ANSWER ({r['arm']}): {ans!r}\nREAD AS: {arms['ROUTED'][i]['pred']!r} -> {'RIGHT' if arms['ROUTED'][i]['right'] else 'wrong'}"
                         f" (the right answer: {items[i]['target']!r}; plain was {'right' if P[i]['right'] else 'wrong'}, habit was {'right' if H[i]['right'] else 'wrong'})\n")
        open(os.path.join(R.OUT, 'HER_20_EXCHANGES_ROUTED.txt'), 'w').write(
            '# 20 exchanges from the ROUTED arm on the fresh set (one per read family, seed 1120), plain text\n\n' + '\n'.join(lines))
    R.save(f'report_{set_name}.json', dict(rep, route={i: dict(arm=v['arm'], h=v['habit_right_nn'], p=v['plain_right_nn']) for i, v in rt.items()}))
    print(json.dumps({a: dict(mean=v['mean'], pooled=v['pooled'], wpr=v.get('words_per_right_answer'), cap=v.get('cap_hits'),
                              unread=v.get('unreadable')) for a, v in rep['arms'].items()}, indent=1))
    for k in ('random_over_1000_seeds', 'pass_line', 'router', 'gates', 'seven_object_siblings', 'near_copies_of_night_items'):
        if k in rep:
            print(k, json.dumps(rep[k])[:900])
    print('ceiling', rep['ceiling_never_a_result']['mean'])
    print('plain cap hits', rep['plain_cap_hits_per_family'])


if __name__ == '__main__':
    main()
