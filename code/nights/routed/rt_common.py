"""THE NIGHT SHE LEANS ON WHERE IT HELPS (card ../../CARD_ROUTED_NIGHT_1120.md, addendum 1 rules): shared parts.
Everything new lives under word_table/routed/. The test bed (items, stream, the CoT prompt and reader) comes through
../wt_common.py (copied from the sibling, hash-checked); the watcher's states are the sibling's own stored layer-14
states (hashed copies in sibling_copies/, its recipe in s2_watcher.py: unit(E - centre), cosine)."""
import hashlib
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import wt_common as C  # noqa: E402

OUT = os.path.join(C.DATA, 'routed', 'out')                 # release: under the data root
SIB = os.path.join(C.DATA, 'routed', 'sibling_copies')
SEED = 1120
K_NEIGH = 5
CAP = 320
CAP_RAISED = 640


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, name)
    with open(p + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    os.replace(p + '.tmp', p)
    return p


def load(name):
    return json.load(open(os.path.join(OUT, name)))


def read_jsonl(name):
    return C.read_jsonl(os.path.join(OUT, name))


# ---------------------------------------------------------------- the watcher (the sibling's recipe, its stored states)
_W = None


def unit(x):
    """COPIED from the sibling's s2_watcher.py."""
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)


def watcher():
    """id -> centred unit layer-14 state (the sibling's stored float32 states of all 6,504 items)."""
    global _W
    if _W is None:
        ids = json.load(open(os.path.join(SIB, 'emb_ids.json')))
        E = np.load(os.path.join(SIB, 'emb_L14.npy'))
        mu = np.load(os.path.join(SIB, 'centre_vec.npy'))
        Z = unit(E - mu)
        _W = ({i: k for k, i in enumerate(ids)}, Z)
    return _W


# ---------------------------------------------------------------- the plain cap of a family
def fam_cap(fam):
    """THE CAP RULE (plain only): 320; 640 for a family in caps.json 'raised' (over 10% cap hits at 320 on its stream
    items); each later amendment (out/caps_amend.json, a list, written only by the rule 'over 10% cap hits at the
    family's cap -> double it') doubles it again."""
    caps = load('caps.json')
    c = CAP_RAISED if fam in caps['raised'] else CAP
    p = os.path.join(OUT, 'caps_amend.json')
    if os.path.exists(p):
        for am in json.load(open(p)):
            if fam in am['families']:
                c = am['cap']
    return c


# ---------------------------------------------------------------- answers
def sib_plain():
    """The sibling's plain answers (arm A, CoT, cap 320) by item id, from my hashed copy."""
    ev = C.load_stream()
    out = {}
    for r in C.read_jsonl(C.sib_file('arm_A.jsonl')):
        assert ev[int(r['key'])]['id'] == r['id']
        out[r['id']] = r
    return out
