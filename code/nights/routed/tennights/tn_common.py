"""TEN NIGHTS IN A ROW (card ../../../CARD_NIGHTS_IN_A_ROW_1120.md): shared parts. The test bed, prompt, reader and
generation are the routed night's (../rt_common.py -> ../../wt_common.py); router 1's vote is the frozen
rt_report.route; the watcher's states are the sibling's (rt_common.watcher)."""
import json
import os
import random
import sys

TN = os.path.dirname(os.path.abspath(__file__))
ROUTED = os.path.dirname(TN)
sys.path.insert(0, ROUTED)
import rt_common as R  # noqa: E402
import rt_report as T  # noqa: E402

C = R.C
DROUTED = os.path.join(R.C.DATA, 'routed')        # release: every data folder is under the data root
OUT = os.path.join(DROUTED, 'tennights', 'out')
AD = os.path.join(OUT, 'adapters')
RD = os.path.join(OUT, 'reads')
ROW150 = os.path.join(DROUTED, 'rows', 'dose150', 'out')
SEALED = os.path.join(DROUTED, 'rows', 'sealed', 'out')
ARMS = ('alone', 'stacked', 'stacked_rev', 'replay', 'replay_rev', 'kept', 'sum')
READ_NIGHTS = (1, 2, 5, 10)
for d in (OUT, AD, RD):
    os.makedirs(d, exist_ok=True)


def jload(name):
    return json.load(open(os.path.join(OUT, name)))


def plan():
    return jload('plan.json')


def order(arm):
    """The days in the order this arm lives them (1-based day numbers)."""
    return list(range(10, 0, -1)) if arm.endswith('_rev') else list(range(1, 11))


def adapter(arm, k=None, day=None):
    """The add-on file of an arm after its night k (ALONE: the day's own add-on)."""
    if arm == 'alone':
        return os.path.join(AD, f'alone_d{day}.pt')
    if arm == 'sum':
        return os.path.join(AD, 'sum_n10.pt')
    if k == 1 and arm in ('stacked', 'replay'):
        return adapter('alone', day=1)          # night 1 of these arms IS alone's night of day 1 (same recipe, same seeds)
    if k == 1 and arm in ('stacked_rev', 'replay_rev'):
        return adapter('alone', day=10)
    return os.path.join(AD, f'{arm}_n{k}.pt')


def jobs_met(arm, k):
    p = plan()
    return [j for d in order(arm)[:k] for j in p['days'][str(d)]]


def set_ids(set_name, jobs=None):
    """'986' = the fresh read set (20 jobs); 'sealed' = the sealed read set (19 jobs; penguins has none); 'check' = the
    150+ row's morning check (604 items). Both read sets are SEEN."""
    if set_name == '986':
        fr = R.load('fresh.json')
    elif set_name == 'sealed':
        fr = json.load(open(os.path.join(SEALED, 'fresh.json')))
    elif set_name == 'check':
        items, _ = C.load_items()
        ids = json.load(open(os.path.join(ROW150, 'split.json')))['check']
        return [i for i in ids if jobs is None or items[i]['fam'] in jobs]
    else:
        raise ValueError(set_name)
    return [i for f in fr['read_families'] if (jobs is None or f in jobs) for i in fr['fresh'][f]]


def plain_rows(set_name):
    """The existing plain answers: the 986 (routed/out), the sealed set (rows/sealed), the check (the 150+ row's)."""
    items, _ = C.load_items()
    keep = R.OUT
    R.OUT = {'986': keep, 'sealed': SEALED, 'check': ROW150}[set_name]
    rows = T.plain_rows('check' if set_name == 'check' else 'fresh', items, R.load('caps.json'))
    R.OUT = keep
    return rows


def load_into(mdl, path):
    """Copy an add-on's A and B into an already wrapped model (rank 16 everywhere, or the SUM's rank 160)."""
    import torch
    import lora
    sd = torch.load(path, map_location='cpu')
    for i, layer in enumerate(mdl.model.layers):
        for t in lora.TARGETS:
            pn, ch = t.split('.')
            m = getattr(getattr(layer, pn), ch)
            m.A.data.copy_(sd[f'{i}.{t}.A'].to(m.A.device))
            m.B.data.copy_(sd[f'{i}.{t}.B'].to(m.B.device))
