"""ROUTER 2 on SEEN items only (no model): the written list (RESULT, 'ROUTER 2: THE SHORT LIST, WRITTEN FIRST', and
'ROUTER 2, AMENDED ON THE LAB'S ORDER'). (a') silence: her 5 nearest morning-check items not all of one job -> plain
(the old (a), the watcher's cut-off, kept as SILENCE = 'cut').
(b) V0 router 1 | V1 15 neighbours weighted exp((cos - cos_nearest) / 0.05) | V2 the habit's confidence >= t (t: most
right answers on the row's own morning check; ties -> the higher t) | V3 a logistic fit on the morning check (V1 score
with the item left out, confidence; items where exactly one arm is right).
Seen sets: seed 1's rehearsal (1,000) and the 986 under every row. Score of a vote = mean over the seen sets of (its
mean over the 20 read jobs - plain). Controls: random router (same share, 1,000 seeds), shuffled labels (100 seeded
permutations of the check store's labels, the same vote rule refit). usage: router2.py [--votes V0,V1] -> out/router2_seen.json
As a module: decide(vote, target_ids, store, params) is THE ROUTER 2 used for the sealed read."""
import json
import os
import random
import sys

import numpy as np

import rt_common as R
import rt_report as T

C = R.C
MAIN_OUT = R.OUT
CUT = json.load(open(os.path.join(R.SIB, 'watcher_choice.json')))['chosen']['cutoff']
CHOSEN = 'V1'   # picked 14:55 on the 986 with the 150+ night (score 13.30; V3 13.24, V2 11.92, V0 11.60)
_RW = os.path.join(C.DATA, 'routed', 'rows')   # release: under the data root
ROWDIRS = {'seed1': MAIN_OUT, 'seed2': os.path.join(_RW, 'seed2', 'out'),
           'sealed': os.path.join(_RW, 'sealed', 'out'),
           'dose100': os.path.join(_RW, 'dose100', 'out'), 'dose150': os.path.join(_RW, 'dose150', 'out')}
SEEN = [('dose150', 'fresh')]   # the lab, 20 Nov 14:32: picked on the 986 only, with the 150+ night
SILENCE = 'jobs'   # (a') the 5 nearest check items not all of one job -> plain; 'cut' = the old (a)


def conf_of(name):
    p = os.path.join(R.OUT, f'conf_{name}.jsonl')
    return {r['id']: r['conf'] for r in C.read_jsonl(p)} if os.path.exists(p) else None


def load_store(row):
    """The row's morning check: ids, habit-right and plain-right arrays, the habit's confidence, the watcher states."""
    R.OUT = ROWDIRS[row]
    items, _ = C.load_items()
    ids = R.load('split.json')['check']
    cp, ch = T.plain_rows('check', items, R.load('caps.json')), T.habit_rows('check')
    cf = conf_of('check_habit')
    pos, Z = R.watcher()
    st = dict(ids=ids, h=np.array([bool(ch[i]['right']) for i in ids], float), p=np.array([bool(cp[i]['right']) for i in ids], float),
              conf=np.array([cf[i] for i in ids]) if cf else None, Z=Z[[pos[i] for i in ids]],
              fam=np.array([items[i]['fam'] for i in ids]))
    R.OUT = MAIN_OUT
    return st


def neigh(Zt, st):
    cs = Zt @ st['Z'].T
    return cs


def v1_score(cs, st, k=15, tau=0.05, leave_out=None):
    cs = cs.copy()
    if leave_out is not None:
        cs[np.arange(len(cs)), leave_out] = -9
    nn = np.argsort(-cs, axis=1, kind='stable')[:, :k]
    c = np.take_along_axis(cs, nn, 1)
    w = np.exp((c - c[:, :1]) / tau)
    return (w * (st['h'][nn] - st['p'][nn])).sum(1)


def fit_t(conf, h, p):
    best, bt = -1, 1.01
    for t in sorted(set(conf.tolist()) | {0.0, 1.01}, reverse=True):
        s = float(np.where(conf >= t, h, p).sum())
        if s > best:
            best, bt = s, t
    return bt


def fit_logit(X, y, iters=500, lr=0.1):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.zeros(Xs.shape[1])
    for _ in range(iters):
        z = 1 / (1 + np.exp(-Xs @ w))
        w -= lr * (Xs.T @ (z - y) / len(y) + 1e-3 * np.r_[w[:-1], 0])
    return dict(w=w.tolist(), mu=mu.tolist(), sd=sd.tolist())


def params_for(vote, st):
    """What a vote fits on the row's own morning check (nothing from the target items)."""
    if vote == 'V2':
        return dict(t=fit_t(st['conf'], st['h'], st['p']))
    if vote == 'V3':
        cs = st['Z'] @ st['Z'].T
        s = v1_score(cs, st, leave_out=np.arange(len(cs)))
        one = st['h'] != st['p']
        X = np.c_[s, st['conf']][one]
        return fit_logit(X, st['h'][one])
    return {}


def decide(vote, Zt, conf_t, st, prm):
    """THE ROUTER: True = the habit. Silence first: the nearest check item under the watcher's cut-off -> plain."""
    cs = neigh(Zt, st)
    if SILENCE == 'jobs':     # (a') her 5 nearest check items are not all of one job -> she works it out
        nn5 = np.argsort(-cs, axis=1, kind='stable')[:, :5]
        f5 = st['fam'][nn5]
        silent = ~(f5 == f5[:, :1]).all(1)
    else:                     # (a) the nearest check item under the watcher's frozen cut-off
        silent = cs.max(1) < CUT
    if vote == 'V0':
        nn = np.argsort(-cs, axis=1, kind='stable')[:, :5]
        go = st['h'][nn].sum(1) > st['p'][nn].sum(1)
    elif vote == 'V1':
        go = v1_score(cs, st) > 0
    elif vote == 'V2':
        go = conf_t >= prm['t']
    elif vote == 'V3':
        X = (np.c_[v1_score(cs, st), conf_t] - np.array(prm['mu'])) / np.array(prm['sd'])
        go = (np.c_[X, np.ones(len(X))] @ np.array(prm['w'])) > 0
    else:
        raise ValueError(vote)
    return go & ~silent, silent


def evaluate(vote, row, set_name, items, fams, sib_fams, st=None, rng_labels=None):
    st = st or load_store(row)
    if rng_labels is not None:     # the shuffled-label control
        perm = rng_labels.permutation(len(st['ids']))
        st = dict(st, h=st['h'][perm], p=st['p'][perm])
    R.OUT = ROWDIRS[row]
    P, H = T.plain_rows(set_name, items, R.load('caps.json')), T.habit_rows(set_name)
    cf = conf_of(f'{set_name}_habit')
    if set_name == 'fresh':
        fr = R.load('fresh.json')     # the row's own list (the sealed row lists the sealed items under this name)
    R.OUT = MAIN_OUT
    if set_name == 'fresh':
        ids = [i for f in fams for i in fr['fresh'][f]]
        sids = [i for f in sib_fams for i in fr['fresh'][f]]
    else:
        ids = [e['id'] for e in C.load_stream() if e['role'] == 'read' and e['half'] == 2]
        sids = []
    pos, Z = R.watcher()
    allids = ids + sids
    conf_t = np.array([cf[i] for i in allids]) if cf else None
    prm = params_for(vote, st)
    go, silent = decide(vote, Z[[pos[i] for i in allids]], conf_t, st, prm)
    g = dict(zip(allids, go))
    right = {i: bool((H[i] if g[i] else P[i])['right']) for i in allids}
    m = T.fam_mean(right, ids, items, fams)[0]
    mp = T.fam_mean({i: bool(P[i]['right']) for i in ids}, ids, items, fams)[0]
    out = dict(vote=vote, row=row, set=set_name, routed=m, plain=mp, gain=round(m - mp, 2), share=round(float(np.mean([g[i] for i in ids])), 3),
               silent_read=int(sum(silent[:len(ids)])), params=prm)
    if sids:
        out['seven'] = dict(plain=sum(bool(P[i]['right']) for i in sids), routed=sum(right[i] for i in sids),
                            share=round(float(np.mean([g[i] for i in sids])), 3), silent=int(sum(silent[len(ids):])), n=len(sids))
    return out, (ids, P, H, g)


def main():
    votes = sys.argv[sys.argv.index('--votes') + 1].split(',') if '--votes' in sys.argv else ['V0', 'V1', 'V2', 'V3']
    items, _ = C.load_items()
    fr = R.load('fresh.json')
    fams, sib = fr['read_families'], fr['sibling_families']
    res = {}
    for v in votes:
        rows = []
        for row, sn in SEEN:
            if not os.path.exists(os.path.join(ROWDIRS[row], f'{sn}_habit.jsonl')):
                continue
            st = load_store(row)
            if v in ('V2', 'V3') and st['conf'] is None:
                continue
            o, (ids, P, H, g) = evaluate(v, row, sn, items, fams, sib, st=st)
            n_h = sum(g[i] for i in ids)
            rnd = []
            for s in range(1000):
                pk = set(random.Random(10_000 + s).sample(ids, n_h))
                rnd.append(T.fam_mean({i: bool((H[i] if i in pk else P[i])['right']) for i in ids}, ids, items, fams)[0])
            o['random_gain'] = round(float(np.mean(rnd)) - o['plain'], 2)
            rs = np.random.RandomState(1120)
            o['shuffled_label_gain'] = round(float(np.mean([evaluate(v, row, sn, items, fams, sib, st=st, rng_labels=rs)[0]['gain']
                                                            for _ in range(100)])), 2)
            rows.append(o)
            print(v, row, sn, {k: o[k] for k in ('routed', 'plain', 'gain', 'random_gain', 'shuffled_label_gain', 'share', 'silent_read')},
                  o.get('seven', ''), flush=True)
        if rows:
            res[v] = dict(score=round(float(np.mean([o['gain'] for o in rows])), 2), n_sets=len(rows), sets=rows)
            print(f'== {v}: score {res[v]["score"]} over {len(rows)} seen sets', flush=True)
    json.dump(dict(cut=CUT, written=C.now(), votes=res), open(os.path.join(MAIN_OUT, 'router2_seen.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
