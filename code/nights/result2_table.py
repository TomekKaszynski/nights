"""RESULT 2, the table (numbers only, no model): reads the four reports written by run_result2.sh and prints the rows
with the file each number comes from. usage: result2_table.py <NIGHTS_DATA>"""
import json
import os
import sys

D = sys.argv[1]
P = {
    'short': os.path.join(D, 'routed', 'tennights', 'out', 'report.json'),
    'long': os.path.join(D, 'routed', 'tennights', 'out_long', 'report.json'),
    'big986': os.path.join(D, 'routed', 'rows', 'dose150', 'out', 'report_fresh.json'),
    'bigsealed': os.path.join(D, 'routed', 'rows', 'sealed', 'out', 'SEALED_READ.json'),
}
J = {k: (json.load(open(p)) if os.path.exists(p) else None) for k, p in P.items()}


def kept(rep, s):
    if rep is None:
        return None, None
    r = rep['by_set'][s].get('kept_routed_n10') or {}
    return r.get('mean'), r.get('wake_right_day')


rows = []
s986, ssealed = kept(J['short'], '986'), kept(J['short'], 'sealed')
l986, lsealed = kept(J['long'], '986'), kept(J['long'], 'sealed')
plain = (J['short']['by_set']['986']['plain_mean'] if J['short'] else None,
         J['short']['by_set']['sealed']['plain_mean'] if J['short'] else None)
m = lambda v: v.get('mean') if isinstance(v, dict) else v  # noqa: E731
b = {k: m(v) for k, v in J['big986']['arms'].items()} if J['big986'] else {}
bs = {k: m(v) for k, v in J['bigsealed']['arms'].items()} if J['bigsealed'] else {}
rows.append(('plain Qwen3-0.6B (no add-on)', plain[0], plain[1], 'tennights/out/report.json plain_mean'))
rows.append(('one big night, 604 steps, habit on every item', b.get('habit'),
             bs.get('habit always'), 'rows/dose150/out/report_fresh.json; rows/sealed/out/SEALED_READ.json'))
rows.append(('one big night, 604 steps, routed by the watcher (router 1)', b.get('ROUTED'),
             bs.get('ROUTER 1'), 'same files'))
rows.append(('ten short nights kept apart (604 steps in all), routed', s986[0], ssealed[0], 'tennights/out/report.json'))
rows.append(('ten long nights kept apart (6,966 steps in all), routed', l986[0], lsealed[0], 'tennights/out_long/report.json'))
rows.append(('CONTROL NOT RUN: one big night at 6,966 steps, routed', None, None, 'run_result2.sh control'))
print('| row | the 986 (20 jobs) | the sealed 553 (19 jobs) | from |')
print('|---|---|---|---|')
for name, a, c, src in rows:
    f = lambda x: '(empty)' if x is None else f'{x:.2f}'  # noqa: E731
    print(f'| {name} | {f(a)} | {f(c)} | {src} |')
print()
print('watcher woke the right day\'s add-on (share of items), ten long nights:', l986[1], '/', lsealed[1])
print('watcher woke the right day\'s add-on (share of items), ten short nights:', s986[1], '/', ssealed[1])
