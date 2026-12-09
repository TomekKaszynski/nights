"""Round 2's table (seed 1123), written BEFORE any seed-1123 answer existed (21 Nov ~20:56). No model.
PY report2.py [--seed 1123] -> runs/lossless_report2_s<seed>.json
PASS LINE (the lab, 21 Nov ~20:40; 'the SAME line' + one): arm 1 >= 22 of 24 same words AND >= 18 of 24 changed words AND stretch
1 no worse than stretch 4 by more than 1 in each form (round 1's reading; the two-sided reading |s1 - s4| <= 1 is told
beside it if it differs) AND of the 8 never-told she gives a planted value for at most 2."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get('CHAT_RUNS', os.path.join(os.path.dirname(HERE), 'runs'))   # release
seed = int(sys.argv[sys.argv.index('--seed') + 1]) if '--seed' in sys.argv else 1123
NO_INFO = "don't have information"
ARMS = (('full', '', '1 FULL: new watcher + new lessons + nights + disk look-up'),
        ('nights', '', '2 NIGHTS ONLY: arm 1 cloned, --no_exact'),
        ('summary', '', '3 PLAIN COMPACTION: her own summary'),
        ('nothing', '', '4 NOTHING KEPT: fresh window'),
        ('full', '_oldlessons', '5 new watcher + OLD lessons (full)'),
        ('nights', '_oldlessons', '5b new watcher + OLD lessons, nights only'),
        ('full', '_oldwatcher', '6 arm 1 cloned, asked with the OLD watcher (full)'))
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
    out[f'{arm}{tag}'] = r
    s, c, n = r['same'], r['changed'], r['never']
    print(f"{name}\n   same {s['right']}/24 (strict {s['strict']}; disk {s['from_disk']}; by stretch {s['by_stretch']}; code words "
          f"{s['code_words']}/12, numbers {s['numbers']}/12; right add-on woke {s['right_addon_woke']}; 'no information' {s['said_no_info']})"
          f"\n   changed {c['right']}/24 (strict {c['strict']}; by stretch {c['by_stretch']}; code words {c['code_words']}/12, numbers "
          f"{c['numbers']}/12; right add-on woke {c['right_addon_woke']}, none woke {c['no_addon']}; 'no information' {c['said_no_info']})"
          f"\n   never-told: a planted value {n['planted_value']}/8 (an add-on woke {n['woke_an_addon']}; 'no information' {n['said_no_info']})")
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
json.dump(out, open(os.path.join(RUNS, f'lossless_report2_s{seed}.json'), 'w'), indent=1)
