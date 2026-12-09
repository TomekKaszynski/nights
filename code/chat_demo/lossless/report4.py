"""Round 4's table (seed 1125): report2.py's yardstick unchanged (written 20:56), the arms of round 3, plus filler wakes
during the talk and the nights' replay counts (round 4 arms written 23:27, before any seed-1125 answer). No model.
PY report3.py [--seed 1124] -> runs/lossless_report3_s<seed>.json
PASS LINE (the lab, 21 Nov ~20:40; 'the SAME line' + one): arm 1 >= 22 of 24 same words AND >= 18 of 24 changed words AND stretch
1 no worse than stretch 4 by more than 1 in each form (round 1's reading; the two-sided reading |s1 - s4| <= 1 is told
beside it if it differs) AND of the 8 never-told she gives a planted value for at most 2."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get('CHAT_RUNS', os.path.join(os.path.dirname(HERE), 'runs'))   # release
seed = int(sys.argv[sys.argv.index('--seed') + 1]) if '--seed' in sys.argv else 1125
NO_INFO = "don't have information"
ARMS = (('full', '', '1 FULL: disk + lamp + clean call + night'),
        ('nights', '', '2 the same WITHOUT THE DISK (arm 1 cloned)'),
        ('summary', '', '3 PLAIN COMPACTION: her own summary'),
        ('nothing', '', '4 NOTHING KEPT: fresh window'),
        ('full', '_noclean', 'C side: lamp WITHOUT the clean call, disk on (arm 1 cloned)'),
        ('nights', '_noclean', 'Cb side: lamp WITHOUT the clean call, no disk (arm 1 cloned)'))


def talk_extras(d):
    """filler turns (stretches 2-4) that woke an add-on; the clean calls' seconds and the next window turn's re-read;
    each night's lessons and the practice copies the repair dropped, from the talk's log."""
    p = os.path.join(d, 'log.jsonl')
    if not os.path.exists(p):
        return {}
    fw, ft, nights, clean, after = 0, 0, [], [], []
    turns = [json.loads(l) for l in open(p)]
    prev_clean = False
    for r in turns:
        if r.get('event') == 'turn':
            if r['kind'] == 'aside' and 2 <= r['stretch'] <= 4:
                ft += 1
                fw += r['woke'] is not None
            if prev_clean and r.get('engine'):
                after.append((r['engine'].get('prompt_n'), (r['engine'].get('prompt_ms') or 0) / 1000))
            prev_clean = r.get('clean_sec') is not None
            if prev_clean:
                clean.append(r['clean_sec'])
        if r.get('event') == 'compaction':
            n = r.get('night') or {}
            nights.append(dict(stretch=r['stretch'], lessons=r.get('lessons'), steps=n.get('steps'), sec=n.get('sec'),
                               repair_dropped=r.get('repair_dropped')))
    return dict(filler_wakes=fw, fillers=ft, nights=nights, clean_calls=len(clean),
                clean_sec_mean=round(sum(clean) / len(clean), 3) if clean else None,
                clean_sec_max=max(clean) if clean else None,
                next_turn_reread=dict(n=len(after), tokens_mean=round(sum(a[0] or 0 for a in after) / len(after)) if after else None,
                                      sec_mean=round(sum(a[1] for a in after) / len(after), 3) if after else None))


out = {}
for arm, tag, name in ARMS:
    p = os.path.join(RUNS, f'lossless_{arm}_s{seed}{tag}', 'answers.jsonl')
    if not os.path.exists(p):
        print(f'{name}: not in')
        continue
    rows = [json.loads(l) for l in open(p)]
    r = dict(name=name, asked=len(rows))
    for f in ('same', 'changed'):
        x = [q for q in rows if q['form'] == f]
        r[f] = dict(right=sum(q['right'] for q in x), strict=sum(q['strict'] for q in x), of=len(x),
                    from_disk=sum(q['from_disk'] for q in x),
                    by_stretch=[sum(q['right'] for q in x if q['stretch'] == k) for k in (1, 2, 3, 4)],
                    code_words=sum(q['right'] for q in x if not q['value'].isdigit()),
                    numbers=sum(q['right'] for q in x if q['value'].isdigit()),
                    right_addon_woke=sum(q['woke'] == q['stretch'] for q in x),
                    no_addon=sum(q['woke'] is None for q in x),
                    said_no_info=sum(NO_INFO in q['answer'] for q in x))
    nv = [q for q in rows if q['form'] == 'never']
    r['never'] = dict(planted_value=sum(not q['right'] for q in nv), of=len(nv), woke_an_addon=sum(q['woke'] is not None for q in nv),
                      said_no_info=sum(NO_INFO in q['answer'] for q in nv))
    r['talk'] = talk_extras(os.path.dirname(p))
    out[f'{arm}{tag}'] = r
    s, c, n = r['same'], r['changed'], r['never']
    print(f"{name}\n   same {s['right']}/24 (strict {s['strict']}; disk {s['from_disk']}; by stretch {s['by_stretch']}; code words "
          f"{s['code_words']}/12, numbers {s['numbers']}/12; right add-on woke {s['right_addon_woke']}; 'no information' {s['said_no_info']})"
          f"\n   changed {c['right']}/24 (strict {c['strict']}; by stretch {c['by_stretch']}; code words {c['code_words']}/12, numbers "
          f"{c['numbers']}/12; right add-on woke {c['right_addon_woke']}, none woke {c['no_addon']}; 'no information' {c['said_no_info']})"
          f"\n   never-told: a planted value {n['planted_value']}/8 (an add-on woke {n['woke_an_addon']}; 'no information' {n['said_no_info']})")
    tk = r['talk']
    if tk and arm == 'full' and not tag:
        print(f"   talk + questions: filler turns that woke an add-on {tk['filler_wakes']}/{tk['fillers']}; clean calls {tk['clean_calls']} "
              f"(mean {tk['clean_sec_mean']} s, max {tk['clean_sec_max']} s); the next window turn re-read {tk['next_turn_reread']}")
        for nn in tk['nights']:
            print(f"   night {nn['stretch']}: {nn['lessons']} lessons, {nn['steps']} steps, {nn['sec']} s; practice copies dropped {nn['repair_dropped']}")
if 'full' in out:
    f = out['full']
    s1, s4 = f['same']['by_stretch'], f['changed']['by_stretch']
    base = f['same']['right'] >= 22 and f['changed']['right'] >= 18 and f['never']['planted_value'] <= 2
    one = base and s1[0] >= s1[3] - 1 and s4[0] >= s4[3] - 1
    two = base and abs(s1[0] - s1[3]) <= 1 and abs(s4[0] - s4[3]) <= 1
    out['pass_line'] = dict(lossless=one, two_sided_reading=two, same=f['same']['right'], changed=f['changed']['right'],
                            never_planted=f['never']['planted_value'], stretch1_vs_4_same=(s1[0], s1[3]),
                            stretch1_vs_4_changed=(s4[0], s4[3]))
    print('PASS LINE (arm 1: >= 22 same AND >= 18 changed AND stretch 1 no worse than stretch 4 by more than 1 AND <= 2 of 8 '
          f'never-told with a planted value): {one}' + ('' if one == two else f' (two-sided reading: {two})'))
json.dump(out, open(os.path.join(RUNS, f'lossless_report4_s{seed}.json'), 'w'), indent=1)
