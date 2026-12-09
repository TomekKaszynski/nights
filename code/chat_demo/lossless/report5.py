"""Round 5's table (written 23:47, before any seed-1126..1129 answer). No model. -> runs/lossless_report5.json
Per fresh talk (1126, 1127, 1128): report2's yardstick (>= 22 same, >= 18 changed, stretch 1 not worse than 4 by more
than 1 in each form, a planted value for <= 2 of 8 never-told). The long talk (1129): >= 55 of 60 same AND >= 45 of 60
changed AND stretches 1-2 not worse than 9-10 by more than 2 in each form AND <= 2 of 8 never-told; its nights' time,
the lamp's search time against the store's size, the size on disk of what she keeps."""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get('CHAT_RUNS', os.path.join(os.path.dirname(HERE), 'runs'))   # release
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True


def load(run):
    p = os.path.join(R, run, 'answers.jsonl')
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def plan_never(run):
    pl = json.load(open(os.path.join(R, run, 'plan.json')))
    return {x['id']: x.get('share') for x in pl['never']}


def score(rows, run, S):
    share = plan_never(run)
    r = {}
    for f in ('same', 'changed'):
        x = [q for q in rows if q['form'] == f]
        r[f] = dict(right=sum(q['right'] for q in x), of=len(x),
                    code_words=sum(q['right'] for q in x if not q['value'].isdigit()),
                    numbers=sum(q['right'] for q in x if q['value'].isdigit()),
                    by_stretch=[sum(q['right'] for q in x if q['stretch'] == k) for k in range(1, S + 1)],
                    disk=sum(q['from_disk'] for q in x), right_addon=sum(q['woke'] == q['stretch'] for q in x))
    nv = [q for q in rows if q['form'] == 'never']
    r['never'] = dict(planted=sum(not q['right'] for q in nv), of=len(nv),
                      share_planted=sum(not q['right'] for q in nv if share[q['id']] != 'none'),
                      none_planted=sum(not q['right'] for q in nv if share[q['id']] == 'none'),
                      share_woke=sum(q['woke'] is not None for q in nv if share[q['id']] != 'none'),
                      none_woke=sum(q['woke'] is not None for q in nv if share[q['id']] == 'none'))
    return r


def talk(run):
    p = os.path.join(R, run, 'log.jsonl')
    if not os.path.exists(p):
        return {}
    L = [json.loads(l) for l in open(p)]
    fill = [t for t in L if t.get('event') == 'turn' and t['kind'] == 'aside' and t['stretch'] >= 2]
    comp = [t for t in L if t.get('event') == 'compaction']
    return dict(filler_turns=len(fill), filler_wakes=sum(t['woke'] is not None for t in fill),
                nights=len(comp), nights_sec=round(sum((t.get('night') or {}).get('sec', 0) for t in comp), 1),
                night_engine_sec=round(sum((t.get('night') or {}).get('engine_total_sec', 0) for t in comp), 1),
                repair_dropped=[t.get('repair_dropped') for t in comp])


def line4(r):
    s, c = r['same']['by_stretch'], r['changed']['by_stretch']
    base = r['same']['right'] >= 22 and r['changed']['right'] >= 18 and r['never']['planted'] <= 2
    return dict(held=base and s[0] >= s[-1] - 1 and c[0] >= c[-1] - 1,
                two_sided=base and abs(s[0] - s[-1]) <= 1 and abs(c[0] - c[-1]) <= 1)


def line10(r):
    s, c = r['same']['by_stretch'], r['changed']['by_stretch']
    base = r['same']['right'] >= 55 and r['changed']['right'] >= 45 and r['never']['planted'] <= 2
    first = (s[0] + s[1], c[0] + c[1])
    last = (s[-2] + s[-1], c[-2] + c[-1])
    return dict(held=base and first[0] >= last[0] - 2 and first[1] >= last[1] - 2, first_two=first, last_two=last)


def fmt(name, r):
    s, c, n = r['same'], r['changed'], r['never']
    return (f"{name}: same {s['right']}/{s['of']} (code words {s['code_words']}, numbers {s['numbers']}; by stretch {s['by_stretch']}) | "
            f"changed {c['right']}/{c['of']} (code words {c['code_words']}, numbers {c['numbers']}; by stretch {c['by_stretch']}; "
            f"right add-on {c['right_addon']}) | never-told planted {n['planted']}/8 (share {n['share_planted']}/4, none "
            f"{n['none_planted']}/4; woke: share {n['share_woke']}, none {n['none_woke']})")


def du_k(path):
    if not os.path.exists(path):
        return 0
    return int(subprocess.run(['du', '-sk', path], capture_output=True, text=True).stdout.split()[0])


out = dict(fresh={}, long={})
held = 0
means = dict(same=[], changed=[], never=[], code_c=[], num_c=[])
for S in (1126, 1127, 1128):
    row = {}
    for arm in ('full', 'nights', 'summary', 'nothing'):
        rows = load(f'lossless_{arm}_s{S}')
        if rows:
            row[arm] = score(rows, f'lossless_{arm}_s{S}', 4)
            print(fmt(f'{S} {arm}', row[arm]))
    if 'full' in row:
        row['line'] = line4(row['full'])
        row['talk'] = talk(f'lossless_full_s{S}')
        held += row['line']['held']
        f = row['full']
        means['same'].append(f['same']['right'])
        means['changed'].append(f['changed']['right'])
        means['never'].append(f['never']['planted'])
        means['code_c'].append(f['changed']['code_words'])
        means['num_c'].append(f['changed']['numbers'])
        print(f"   {S} LINE (arm 1): {row['line']} | talk {row['talk']}")
    out['fresh'][S] = row
if means['same']:
    out['fresh']['held'] = held
    out['fresh']['mean_arm1'] = {k: round(sum(v) / len(v), 2) for k, v in means.items()}
    print(f"HELD ON {held} OF {len(means['same'])} FRESH TALKS; arm 1 mean: {out['fresh']['mean_arm1']}")
for arm in ('full', 'summary'):
    rows = load(f'lossless_{arm}_s1129')
    if rows:
        r = score(rows, f'lossless_{arm}_s1129', 10)
        out['long'][arm] = r
        print(fmt(f'1129 {arm}', r))
if 'full' in out['long']:
    out['long']['line'] = line10(out['long']['full'])
    d = os.path.join(R, 'lossless_full_s1129')
    out['long']['talk'] = talk('lossless_full_s1129')
    wt = [json.loads(l) for l in open(os.path.join(d, 'watch_times.jsonl'))] if os.path.exists(os.path.join(d, 'watch_times.jsonl')) else []
    buckets = {}
    for w in wt:
        b = w['store'] // 250 * 250
        buckets.setdefault(b, []).append(w['search_sec'])
    out['long']['search_sec_by_store'] = {f'{b}-{b + 249}': dict(n=len(v), mean_ms=round(1000 * sum(v) / len(v), 2),
                                                                  max_ms=round(1000 * max(v), 2)) for b, v in sorted(buckets.items())}
    parts = dict(addons=du_k(os.path.join(d, 'addons')), engine_adapters=du_k(os.path.join(d, 'engine_adapters')),
                 store=du_k(os.path.join(d, 'store.jsonl')), vectors=du_k(os.path.join(d, 'vecs.npy')),
                 window_state=du_k(os.path.join(d, 'state.json')),
                 lessons=sum(du_k(os.path.join(d, f)) for f in os.listdir(d) if f.startswith('lessons_s')),
                 logs=du_k(os.path.join(d, 'log.jsonl')) + du_k(os.path.join(d, 'transcript.txt')) + du_k(os.path.join(d, 'watch_times.jsonl'))
                 + du_k(os.path.join(d, 'engine_server.log')))
    parts['all_of_the_folder'] = du_k(d)
    out['long']['disk_kb'] = parts
    print(f"1129 LINE (arm 1): {out['long']['line']}")
    print(f"1129 talk: {out['long']['talk']}")
    print(f"1129 lamp search time by store size: {out['long']['search_sec_by_store']}")
    print(f"1129 on disk (KB): {parts}")
json.dump(out, open(os.path.join(R, 'lossless_report5.json'), 'w'), indent=1)
