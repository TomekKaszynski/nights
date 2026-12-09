"""TEACHER WORDS: the gates and the read, from teacher/out files only (no model). `python t_report.py [gates|read]`.
Lines as written on the card before any run (L1 to L4); the gate rule and the cap rule as frozen in
FROZEN_CHOICES_TEACHER.md (written before the first night)."""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOUT = os.environ.get('TEACH_OUT', os.path.join(HERE, 'teach_out'))   # release: this result's work folder
IV_OUT = os.environ.get('IV_OUT', os.path.join(HERE, 'out'))          # release: where items.json is
SEVEN = ('logical_deduction_seven_objects', 'tracking_shuffled_objects_seven_objects')
WORKED_WORDS, GATE_RIGHT, GATE_WORKED, N_GATE = 20, 28, 30, 40


def rows(fname):
    p = os.path.join(TOUT, fname)
    out = {}
    if os.path.exists(p):
        for l in open(p):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            out[r['key']] = r
    return out


def words(t):
    return len(t.split())


def gate(arm, steps):
    g = json.load(open(os.path.join(TOUT, 'gate_ids.json')))
    import re
    grp = re.search(r'(\d+)$', arm).group(1)
    rs = rows(f'gate_{arm}_s{steps}.jsonl')
    ids = g['gate'][grp]
    if len(rs) < len(ids):
        return None
    right = sum(rs[i]['right'] for i in ids)
    worked = sum(words(rs[i]['out']) >= WORKED_WORDS for i in ids)
    bare_night = arm.startswith('B')
    taken = right >= GATE_RIGHT and (bare_night or worked >= GATE_WORKED)
    w = sorted(words(rs[i]['out']) for i in ids)
    return dict(arm=arm, steps=steps, right=right, n=len(ids), worked=worked, cap_hits=sum(rs[i]['cap'] for i in ids),
                median_words=w[len(w) // 2], taken=taken,
                rule=('bare night: taken = right on at least 28 of 40' if bare_night else
                      'worked-answer night: taken = right on at least 28 of 40 AND at least 30 of 40 written as worked '
                      'answers (20 words or more)'),
                plain_beside=g['plain_beside_from_out_06b'][grp], right_line_met=right >= GATE_RIGHT)


def table(fname):
    return table_from(rows(fname))


def table_from(rs):
    ri = json.load(open(os.path.join(TOUT, 'read_ids.json')))
    items = {it['id']: it for it in json.load(open(os.path.join(IV_OUT, 'items.json')))['items']}
    if len(rs) < 500:
        return None
    jobs = {}
    for i in ri['read400'] + ri['seven100']:
        jobs.setdefault(items[i]['fam'], []).append(rs[i])
    per = {f: dict(pct=round(100 * sum(r['right'] for r in v) / len(v), 1), n=len(v),
                   cap=sum(r['cap'] for r in v)) for f, v in jobs.items()}
    r400 = [rs[i] for i in ri['read400']]
    r100 = [rs[i] for i in ri['seven100']]
    readj = [f for f in per if f not in SEVEN]
    assert len(readj) == 20

    def wpr(rr):
        w = [words(r['out']) for r in rr if r['right']]
        return round(sum(w) / max(1, len(w)), 1)
    return dict(
        mean20=round(sum(per[f]['pct'] for f in readj) / 20, 2),
        seven_right_of_100=sum(r['right'] for r in r100),
        cap400=sum(r['cap'] for r in r400), cap100=sum(r['cap'] for r in r100),
        cap400_over10=sum(r['cap'] for r in r400) > 40, cap100_over10=sum(r['cap'] for r in r100) > 10,
        right_while_capped=sum(1 for r in r400 + r100 if r['cap'] and r['right']),
        words_per_right_400=wpr(r400), words_per_right_100=wpr(r100),
        per_job=per)


def read_all():
    import re  # release: the arms are the read files present in TEACH_OUT (the lab took them from its driver's file)
    arms = {'plain': 'read_plain.jsonl'}
    for fn in sorted(os.listdir(TOUT)):
        m = re.fullmatch(r'read_([A-Za-z0-9]+(?:_[0-9]+)?)_s([0-9]+)\.jsonl', fn)
        if m:
            arms[m.group(1)] = fn
    T = {a: table(f) for a, f in arms.items()}
    T = {a: t for a, t in T.items() if t}
    rep = dict(arms=T, lines={})
    P, TT, B = T.get('plain'), T.get('T323'), T.get('B323')
    if P and TT and B:
        l1 = dict(T323_minus_plain=round(TT['mean20'] - P['mean20'], 2), T323_minus_B323=round(TT['mean20'] - B['mean20'], 2))
        l1['met'] = l1['T323_minus_plain'] >= 5 and l1['T323_minus_B323'] >= 5
        l1['comparable'] = not (TT['cap400_over10'] or P['cap400_over10'] or B['cap400_over10'])
        diffs = {f: round(TT['per_job'][f]['pct'] - P['per_job'][f]['pct'], 1) for f in TT['per_job'] if f not in SEVEN}
        l2 = dict(worst=min(diffs.values()), jobs_more_than_10_under=[f for f, d in diffs.items() if d < -10],
                  per_job_T323_minus_plain=diffs)
        l2['met'] = not l2['jobs_more_than_10_under']
        l4 = dict(T323_seven=TT['seven_right_of_100'], plain_seven=P['seven_right_of_100'],
                  diff=TT['seven_right_of_100'] - P['seven_right_of_100'],
                  comparable=not (TT['cap100_over10'] or P['cap100_over10']))
        l4['met'] = l4['diff'] >= 5
        rep['lines'].update(L1=l1, L2=l2, L4=l4)
    if T.get('T148') and T.get('O148'):
        d = round(T['T148']['mean20'] - T['O148']['mean20'], 2)
        rep['lines']['L3'] = dict(T148_minus_O148=d, verdict=('teacher\'s words beat her own' if d >= 3 else
                                                               'no difference shown' if abs(d) < 3 else
                                                               'her own words beat the teacher\'s'),
                                  comparable=not (T['T148']['cap400_over10'] or T['O148']['cap400_over10']))
    with open(os.path.join(TOUT, 'report.json.tmp'), 'w') as f:
        json.dump(rep, f, indent=1)
    os.replace(os.path.join(TOUT, 'report.json.tmp'), os.path.join(TOUT, 'report.json'))
    return rep


def md(rep):
    A = [a for a in ['plain', 'B323', 'T323', 'T148', 'O148', 'T17_188', 'T4_188', 'T8_188']
         if a in rep['arms']]
    T = rep['arms']
    jobs = sorted(T['plain']['per_job'])
    L = ['| job | ' + ' | '.join(A) + ' |', '|---|' + '---|' * len(A)]
    for f in [j for j in jobs if j not in SEVEN] + list(SEVEN):
        L.append(f'| {f} | ' + ' | '.join(f"{T[a]['per_job'][f]['pct']}" + (f" ({T[a]['per_job'][f]['cap']} cap)" if T[a]['per_job'][f]['cap'] else '') for a in A) + ' |')
    L.append('| MEAN over the 20 jobs (400) | ' + ' | '.join(str(T[a]['mean20']) for a in A) + ' |')
    L.append('| seven-object, right of 100 | ' + ' | '.join(str(T[a]['seven_right_of_100']) for a in A) + ' |')
    L.append('| cap hits on the 400 / on the 100 | ' + ' | '.join(f"{T[a]['cap400']} / {T[a]['cap100']}" for a in A) + ' |')
    L.append('| right while capped | ' + ' | '.join(str(T[a]['right_while_capped']) for a in A) + ' |')
    L.append('| words per right answer, 400 / 100 | ' + ' | '.join(f"{T[a]['words_per_right_400']} / {T[a]['words_per_right_100']}" for a in A) + ' |')
    return '\n'.join(L)


def her_ten(steps):
    ri = json.load(open(os.path.join(TOUT, 'read_ids.json')))
    items = {it['id']: it for it in json.load(open(os.path.join(IV_OUT, 'items.json')))['items']}
    rs = rows(f'read_T323_s{steps}.jsonl')
    rng = random.Random('1120-teacher-her10')
    ar = rng.sample([i for i in ri['read400'] if i.startswith('multistep_arithmetic_two')], 3)
    sv = rng.sample(ri['seven100'], 3)
    ot = rng.sample([i for i in ri['read400'] if not i.startswith('multistep_arithmetic_two')], 4)
    out = []
    for i in ar + sv + ot:
        r = rs[i]
        out.append(f"===== {i} | the key: {items[i]['target']} | her answer read as: {r['pred']} | "
                   f"{'RIGHT' if r['right'] else 'WRONG'} | {r['ntok']} tokens{' (CAP HIT)' if r['cap'] else ''}\n"
                   f"QUESTION:\n{items[i]['input']}\n\nHER ANSWER (after the night on the 8B's words):\n{r['out']}\n")
    p = os.path.join(TOUT, 'her_ten_after_T323.txt')
    open(p, 'w').write('\n'.join(out))
    return p


# ---------------------------------------------------------------- ADDENDUM 1: the cut answers again at cap 2,048
def loop_end(text):
    """FROZEN before the re-answers were read: an answer 'ends in a loop' when some word 12-gram that lies in its last
    200 words occurs 3 times or more in the whole answer."""
    w = text.split()
    grams = {}
    for k in range(len(w) - 11):
        g = ' '.join(w[k:k + 12])
        grams[g] = grams.get(g, 0) + 1
    last = w[-200:]
    return any(grams.get(' '.join(last[k:k + 12]), 0) >= 3 for k in range(max(0, len(last) - 11)))


def name(arm, steps, cap=1024):
    pre = 'read' if cap == 1024 else f'read{cap}'
    return f'{pre}_plain.jsonl' if arm == 'plain' else f'{pre}_{arm}_s{steps}.jsonl'


def merged(arm, steps):
    r1, r2 = rows(name(arm, steps)), rows(name(arm, steps, 2048))
    cut = [k for k, r in r1.items() if r['cap']]
    if len(r1) < 500 or any(k not in r2 for k in cut):
        return None, None
    return {k: (r2[k] if k in r2 else r) for k, r in r1.items()}, {k: r2[k] for k in cut}


def addendum(arms):
    ri = json.load(open(os.path.join(TOUT, 'read_ids.json')))
    out = dict(rule='ADDENDUM 1 of the card: every answer cut at 1,024 is answered again at 2,048 (same code, greedy) '
                    'and replaces the cut one; frozen cap rule: over 40 cut on the 400 or over 10 on the 100 = said, '
                    'not compared; read once; no third cap.', arms={}, lines={})
    for arm, steps in arms.items():
        m, re2 = merged(arm, steps)
        if m is None:
            continue
        t = table_from(m)
        side = {}
        for fam in SEVEN:
            ids = [i for i in ri['seven100'] if i.startswith(fam)]
            nc = [m[i] for i in ids if not m[i]['cap']]
            side[fam] = dict(right_of_50=sum(m[i]['right'] for i in ids), cut_at_2048=sum(m[i]['cap'] for i in ids),
                             right_among_not_cut=sum(r['right'] for r in nc), not_cut=len(nc))
        loops = dict(re_answered=len(re2), finished_at_2048=sum(not r['cap'] for r in re2.values()),
                     still_cut=sum(r['cap'] for r in re2.values()),
                     right_after_re_answer=sum(r['right'] for r in re2.values()),
                     end_in_loop=sum(loop_end(r['out']) for r in re2.values()),
                     end_in_loop_among_still_cut=sum(loop_end(r['out']) for r in re2.values() if r['cap']))
        out['arms'][arm] = dict(steps=steps, table=t, seven_jobs=side, re_answered=loops)
    A = out['arms']
    if all(a in A for a in ('plain', 'B323', 'T323')):
        P, B, T = A['plain']['table'], A['B323']['table'], A['T323']['table']
        in400 = not (P['cap400_over10'] or B['cap400_over10'] or T['cap400_over10'])
        in100 = not (P['cap100_over10'] or T['cap100_over10'])
        l1 = dict(inside_cap_rule=in400, T323=T['mean20'], plain=P['mean20'], B323=B['mean20'],
                  T323_minus_plain=round(T['mean20'] - P['mean20'], 2), T323_minus_B323=round(T['mean20'] - B['mean20'], 2))
        l1['met'] = (l1['T323_minus_plain'] >= 5 and l1['T323_minus_B323'] >= 5) if in400 else 'not compared (cap rule)'
        l4 = dict(inside_cap_rule=in100, T323=T['seven_right_of_100'], plain=P['seven_right_of_100'],
                  diff=T['seven_right_of_100'] - P['seven_right_of_100'])
        l4['met'] = (l4['diff'] >= 5) if in100 else ('STILL CUT OVER THE RULE AT 2,048: at this size she does not '
                                                     'finish a seven-object deduction in the teacher\'s long style; '
                                                     'no third cap')
        out['lines'] = dict(L1=l1, L4=l4)
    p = os.path.join(TOUT, 'addendum1.json')
    with open(p + '.tmp', 'w') as f:
        json.dump(out, f, indent=1)
    os.replace(p + '.tmp', p)
    return out


# ---------------------------------------------------------------- ADDENDUM 2: the frontier teacher's lines
def redraw(ra, rb, n=4000, seed='1120-teacher-redraw'):
    """The paired redraw: n times, inside each of the 20 read jobs its 20 items are drawn again with replacement (the
    same draw for both arms); the mean over the jobs of A minus B. Returns (2.5th, 50th, 97.5th) percentiles."""
    ri = json.load(open(os.path.join(TOUT, 'read_ids.json')))
    jobs = {}
    for i in ri['read400']:
        jobs.setdefault(i.split('#')[0], []).append(i)
    rng = random.Random(seed)
    d = {f: [int(ra[i]['right']) - int(rb[i]['right']) for i in v] for f, v in jobs.items()}
    out = []
    for _ in range(n):
        tot = 0.0
        for f, v in d.items():
            tot += sum(v[rng.randrange(len(v))] for _ in range(len(v))) / len(v)
        out.append(100 * tot / len(d))
    out.sort()
    return round(out[int(0.025 * n)], 2), round(out[n // 2], 2), round(out[int(0.975 * n) - 1], 2)


def tokens_per_answer(rs, ids):
    return round(sum(rs[i]['ntok'] for i in ids) / len(ids), 1)


def seven2048(arms):
    """the lab, 21 Nov ~00:45: ADDENDUM 1 for the seven-object items only. Per arm: each seven-object answer cut at 1,024
    is replaced by its 2,048 answer; deduction seven and tracking seven, right of 50, cut at 2,048, tokens an answer;
    re-answered: how many finish, are right, end in a loop (loop_end, frozen)."""
    ri = json.load(open(os.path.join(TOUT, 'read_ids.json')))
    out = {}
    for arm, steps in arms.items():
        r1, r2 = rows(name(arm, steps)), rows(name(arm, steps, 2048))
        cut = [i for i in ri['seven100'] if r1[i]['cap']]
        if any(i not in r2 for i in cut):
            out[arm] = 'pending'
            continue
        m = {i: (r2[i] if i in cut else r1[i]) for i in ri['seven100']}
        row = {}
        for fam in SEVEN:
            ids = [i for i in ri['seven100'] if i.startswith(fam)]
            row[fam] = dict(right_of_50=sum(m[i]['right'] for i in ids), cut_at_2048=sum(m[i]['cap'] for i in ids),
                            right_at_1024=sum(r1[i]['right'] for i in ids), cut_at_1024=sum(r1[i]['cap'] for i in ids),
                            tokens_per_answer=round(sum(m[i]['ntok'] for i in ids) / len(ids), 1))
        re = [r2[i] for i in cut]
        row['re_answered'] = dict(n=len(re), finished=sum(not r['cap'] for r in re), right=sum(r['right'] for r in re),
                                  still_cut=sum(r['cap'] for r in re), end_in_loop=sum(loop_end(r['out']) for r in re),
                                  end_in_loop_among_still_cut=sum(loop_end(r['out']) for r in re if r['cap']))
        row['right_of_100'] = sum(m[i]['right'] for i in ri['seven100'])
        row['cut_of_100_at_2048'] = sum(m[i]['cap'] for i in ri['seven100'])
        out[arm] = row
    p = os.path.join(TOUT, 'seven2048.json')
    with open(p + '.tmp', 'w') as f:
        json.dump(out, f, indent=1)
    os.replace(p + '.tmp', p)
    return out


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'read'
    if what == 'gates':
        for a in sys.argv[2:]:
            arm, s = a.split(':')
            print(json.dumps(gate(arm, int(s))))
    else:
        rep = read_all()
        print(json.dumps(rep['lines'], indent=1))
        if 'plain' in rep['arms']:
            print(md(rep))
            # release: the paired redraw of each arm against plain on the 400 (the lab's own function, unchanged)
            P = rows('read_plain.jsonl')
            for a in rep['arms']:
                if a != 'plain':
                    print(a, 'minus plain, paired redraw (2.5th, 50th, 97.5th):', redraw(rows(f"read_{a}_s162.jsonl"), P)
                          if len(rows(f"read_{a}_s162.jsonl")) == 500 else 'n/a')
