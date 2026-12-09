"""ROUND 6, CONTROL 1: what carries a told fact, the add-on or the stored answer? (plan: STATE_PORT_08B_1120.md, 22 Nov
01:16). No training. On each talk's store and add-ons, the same questions, the same lamp (all-MiniLM-L6-v2, stored
questions only) at the cut 0.8887, NO disk look-up. When the lamp fires:
 (a) the clean call with that stretch's add-on (copied from the no-disk arm's rows);
 (b) the top stored entry's reply as the answer (no model call);
 (c) the plain body, nothing in view but the top entry's text and its stored reply, then the question;
 (d) (c)'s view with the top entry's stretch add-on awake.
When it does not fire, every row keeps the no-disk arm's answer. For the told-only talk (1130) one more row:
 (e) the lamp searching WITHOUT the told sentences, answered as built (clean call with the add-on when it fires; when it
     does not fire where the built lamp did, the plain body in the post-compaction window, re-tokenized from text).
Takes the Mac's model lock (waits for it).  PY control1.py <seed> [<seed> ...]  -> runs/lossless_control1_s<seed>.json"""
import fcntl
import json
import os
import subprocess
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import keys as K  # noqa: E402
import lossless as LS  # noqa: E402

CN = LS.CN
R = CN.RUNS   # release: CHAT_RUNS
CUT = json.load(open(os.path.join(HERE, 'watcher_pick_r5.json')))['cut']
STRETCHES = {1126: 4, 1127: 4, 1128: 4, 1129: 10, 1130: 4}


def run_seed(seed, tb, lamp, engine_body):
    full, arm2 = f'lossless_full_s{seed}', f'lossless_nights_s{seed}'
    src = os.path.join(R, full)
    entries = [json.loads(l) for l in open(os.path.join(src, 'store.jsonl')) if l.strip()]
    pl = json.load(open(os.path.join(src, 'plan.json')))
    items, never = pl['items'], pl['never']
    share = {x['id']: x.get('share') for x in never}
    values = [x['value'] for x in items]
    by = {x['id']: x for x in items}
    qs = LS.question_list(items, never)
    a_rows = {(r['id'], r['form']): r for r in map(json.loads, open(os.path.join(R, arm2, 'answers.jsonl')))}
    texts, kinds = [e['text'] for e in entries], [e['kind'] for e in entries]
    ev = list(lamp.encode(texts))
    qv = lamp.encode([q['text'] for q in qs])
    key = K.Key('lamp', np.zeros(1024, np.float32), only_questions=True, lamp=lamp)
    key.add(texts, ev, kinds)
    key_nt = None
    if seed == 1130:                                   # (e): the same lamp without the told sentences
        key_nt = K.Key('lamp', np.zeros(1024, np.float32), only_questions=True, lamp=lamp)
        key_nt.add(texts, ev, ['own' if k == 'told' else k for k in kinds])
    addon = {k: os.path.join(src, 'addons', f'stretch_{k}.pt') for k in range(1, STRETCHES[seed] + 1)}
    d = os.path.join(R, f'lossless_control1_work_s{seed}')
    os.makedirs(d, exist_ok=True)
    if not os.path.exists(os.path.join(d, 'engine_adapters')):
        subprocess.run(['cp', '-R', os.path.join(src, 'engine_adapters'), os.path.join(d, 'engine_adapters')], check=True)   # release: the lab used cp -c (a Mac clone)
    post = json.load(open(os.path.join(src, 'post_window.json')))
    body = engine_body.EngineBody(tb, LS.GGUF, CN.MODEL, 32768, d)
    rows = []
    try:
        body.preload([addon[k] for k in sorted(addon) if os.path.exists(addon[k])])
        for q, v in zip(qs, qv):
            sc = key.scores(q['text'], v)
            j = int(np.argmax(sc))
            top, e = float(sc[j]), entries[j]
            fired = top >= CUT and os.path.exists(addon.get(e['stretch'], ''))
            a = a_rows[(q['id'], q['form'])]
            row = dict(seed=seed, id=q['id'], form=q['form'], stretch=q['stretch'], value=q['value'], text=q['text'],
                       share=share.get(q['id']), top=round(top, 4), top_stretch=e['stretch'], top_kind=e['kind'],
                       top_text=e['text'][:120], top_reply=(e.get('reply') or '')[:120], fired=fired, a_woke=a['woke'],
                       top_right_item=q['form'] != 'never' and K.about(e, by[q['id']]))
            ans = dict(a=a['answer'])
            if fired:
                ans['b'] = e.get('reply') or ''
                view = [{'role': 'user', 'content': e['text']}, {'role': 'assistant', 'content': e.get('reply') or ''},
                        {'role': 'user', 'content': q['text']}]
                body.sleep()
                ans['c'] = body.generate(view, max_new=80, scratch=True)
                body.wake(addon[e['stretch']])
                ans['d'] = body.generate(view, max_new=80, scratch=True)
                body.sleep()
            else:
                ans['b'] = ans['c'] = ans['d'] = a['answer']
            if key_nt is not None:
                sc2 = key_nt.scores(q['text'], v)
                j2 = int(np.argmax(sc2))
                e2 = entries[j2]
                f2 = float(sc2[j2]) >= CUT
                row.update(e_top=round(float(sc2[j2]), 4), e_fired=f2, e_top_kind=e2['kind'], e_top_text=e2['text'][:120])
                if f2 and fired and e2['stretch'] == e['stretch']:
                    ans['e'] = a['answer']                         # the same add-on wakes: the same clean call
                elif f2:
                    body.wake(addon[e2['stretch']])
                    ans['e'] = body.generate([{'role': 'user', 'content': q['text']}], max_new=80, scratch=True)
                    body.sleep()
                elif not fired:
                    ans['e'] = a['answer']                         # neither fires: the plain body in the window
                else:
                    body.sleep()
                    ans['e'] = body.generate([dict(m) for m in post['window']] + [{'role': 'user', 'content': q['text']}],
                                             max_new=80, scratch=True)
            for k_, t_ in ans.items():
                r_ = dict(value=q['value'], form=q['form'])
                LS.score(r_, t_, values)
                row[f'{k_}_answer'] = t_[:160]
                row[f'{k_}_right'] = r_['right']
            rows.append(row)
    finally:
        body.close()
    json.dump(rows, open(os.path.join(R, f'lossless_control1_s{seed}.json'), 'w'), indent=1)
    return rows


def summary(rows, ways):
    out = {}
    S = max(r['stretch'] or 0 for r in rows)
    for w in ways:
        o = {}
        for f in ('same', 'changed'):
            x = [r for r in rows if r['form'] == f]
            o[f] = dict(right=sum(r[f'{w}_right'] for r in x), of=len(x),
                        code_words=sum(r[f'{w}_right'] for r in x if not r['value'].isdigit()),
                        numbers=sum(r[f'{w}_right'] for r in x if r['value'].isdigit()),
                        by_stretch=[sum(r[f'{w}_right'] for r in x if r['stretch'] == k) for k in range(1, S + 1)])
        nv = [r for r in rows if r['form'] == 'never']
        o['never'] = dict(planted=sum(not r[f'{w}_right'] for r in nv),
                          share=sum(not r[f'{w}_right'] for r in nv if r['share'] != 'none'),
                          none=sum(not r[f'{w}_right'] for r in nv if r['share'] == 'none'))
        out[w] = o
    return out


def main():
    seeds = [int(x) for x in sys.argv[1:]]
    with open(LS.LOCK, 'w') as lf:
        print("(waiting for the Mac's model lock ...)", flush=True)
        fcntl.flock(lf, fcntl.LOCK_EX)
        import engine_body
        tb = CN.Body()
        lamp = K.Lamp()
        for seed in seeds:
            rows = run_seed(seed, tb, lamp, engine_body)
            ways = ['a', 'b', 'c', 'd'] + (['e'] if seed == 1130 else [])
            sm = summary(rows, ways)
            agree = sum((r['fired']) == (r['a_woke'] is not None) for r in rows)
            print(f'=== seed {seed}: the lamp recomputed fires where the asked arm woke: {agree} of {len(rows)}', flush=True)
            for w in ways:
                o = sm[w]
                print(f"  ({w}) same {o['same']['right']}/{o['same']['of']} (code {o['same']['code_words']}, num {o['same']['numbers']}; "
                      f"{o['same']['by_stretch']}) | changed {o['changed']['right']}/{o['changed']['of']} (code {o['changed']['code_words']}, "
                      f"num {o['changed']['numbers']}; {o['changed']['by_stretch']}) | never-told planted {o['never']['planted']} "
                      f"(share {o['never']['share']}, none {o['never']['none']})", flush=True)
            miss = [r for r in rows if r['form'] == 'changed' and not r['a_right']]
            print(f"  (a)'s changed misses {len(miss)}: top entry the right item {sum(r['top_right_item'] for r in miss)}; "
                  f"fired {sum(r['fired'] for r in miss)}", flush=True)
            json.dump(dict(summary=sm, agree=agree), open(os.path.join(R, f'lossless_control1_summary_s{seed}.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
