"""TEN NIGHTS: THE PLAN (no model; run once, refuses to overwrite). The 20 read jobs in 10 days of 2: the jobs sorted by
name, shuffled with random.Random('1120-tennights-days'), taken two at a time (day 1 = the first two). Each job's items
= the 150+ row's (rows/dose150/out/split.json): its night items (128; 80 for the three marked jobs) and its morning-check
items (32; 20). REPLAY's draws: night k (k >= 2) of order o adds as many items as the day has, drawn without
replacement from the night items of the days already lived in that order, random.Random('1120-replay-<arm>-<k>')."""
import json
import os
import random

import tn_common as N

C = N.C


def main():
    p = os.path.join(N.OUT, 'plan.json')
    assert not os.path.exists(p), 'the plan is written once'
    items, _ = C.load_items()
    fams = sorted(N.R.load('fresh.json')['read_families'])
    random.Random('1120-tennights-days').shuffle(fams)
    days = {str(d): fams[2 * d - 2:2 * d] for d in range(1, 11)}
    sp = json.load(open(os.path.join(N.ROW150, 'split.json')))
    night = {f: sorted(i for i in sp['night'] if items[i]['fam'] == f) for f in fams}
    check = {f: sorted(i for i in sp['check'] if items[i]['fam'] == f) for f in fams}
    day_night = {d: [i for f in js for i in night[f]] for d, js in days.items()}
    replay = {}
    for arm in ('replay', 'replay_rev'):
        o = N.order(arm)
        for k in range(2, 11):
            store = [i for d in o[:k - 1] for i in day_night[str(d)]]
            n = len(day_night[str(o[k - 1])])
            replay[f'{arm}_n{k}'] = sorted(random.Random(f'1120-replay-{arm}-{k}').sample(store, min(n, len(store))))
    steps = {d: -(-len(v) // 8) * 2 for d, v in day_night.items()}
    out = dict(written=C.now(), rule=__doc__.strip(), days=days, night=night, check=check, replay=replay,
               steps_a_night_alone=steps,
               steps_a_night_replay={k: -(-(len(v) + len(day_night[str(N.order(k.rsplit('_n', 1)[0])[int(k.rsplit('_n', 1)[1]) - 1])])) // 8) * 2
                                     for k, v in replay.items()})
    json.dump(out, open(p, 'w'), indent=1)
    for d, js in days.items():
        print(f'day {d}: {js[0]} + {js[1]}; night {len(day_night[d])} items, {steps[d]} steps; check {sum(len(check[f]) for f in js)}')
    print('replay steps', out['steps_a_night_replay'])
    print('sha256', N.R.sha(p))


if __name__ == '__main__':
    main()
