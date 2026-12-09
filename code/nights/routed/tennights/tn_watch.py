"""KEPT APART + THE WATCHER: THE ONE NEW RULE (written and frozen before any answer).
WHICH DAY'S ADD-ON WAKES: the store = the morning-check items of the days lived so far (days 1..k, in the plan's day
order, each day's jobs in the plan's order); for an item, her 5 nearest store items by the watcher (the sibling's
layer-14 states, centred, cosine; the same stable sort as router 1). The day that owns the most of the 5 wakes; a tie
goes to the tied day that owns the nearest of them. Nothing is retrained; no job label of the item is used (only the day
of her own stored check items).
HABIT OR WORKING-OUT (the routed arm, after night 10): router 1's frozen vote (rt_report.route) on the same store,
with each check item's habit label = its own day's ALONE add-on on it, and its plain label = the 150+ row's check plain
answer."""
import numpy as np

import tn_common as N

R = N.R


def store(k):
    p = N.plan()
    return [i for d in range(1, k + 1) for f in p['days'][str(d)] for i in p['check'][f]]


def day_of():
    p = N.plan()
    return {i: d for d in range(1, 11) for f in p['days'][str(d)] for i in p['check'][f]}


def wake(target_ids, k):
    """item -> (the day whose add-on wakes, the 5 nearest store items)."""
    ids = store(k)
    dd = day_of()
    pos, Z = R.watcher()
    Zs = Z[[pos[i] for i in ids]]
    out = {}
    for i in target_ids:
        cs = Zs @ Z[pos[i]]
        nn = np.argsort(-cs, kind='stable')[:5]
        days = [dd[ids[j]] for j in nn]
        cnt = {d: days.count(d) for d in set(days)}
        top = max(cnt.values())
        tied = [d for d in days if cnt[d] == top]
        out[i] = (tied[0], [ids[j] for j in nn])
    return out
