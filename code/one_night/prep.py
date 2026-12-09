"""STAGE 0: the set. Reads the public BBH files (data/bbh), fixes dev / read / sibling families,
the left-out items, the stream order (one seed) and writes out/items.json, out/stream.json, out/stage0.json.
No model is loaded here. Run with python -I."""
import collections
import hashlib
import json
import os
import random
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('BBH_DIR', os.path.join(HERE, 'data', 'bbh'))   # release: the fetched BBH copy
OUT = os.environ.get('IV_OUT', os.path.join(HERE, 'out'))             # release: the work folder
SEED = 1120
N_DEV = 5
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 240   # stream items per read family (after the left-out)
N_LEFT = 10        # items per read family kept out of the stream (label-only pointer check)
N_SIB = int(sys.argv[2]) if len(sys.argv) > 2 else 80  # items per held-out sibling, second half
SIB_HELD = ['logical_deduction_seven_objects', 'tracking_shuffled_objects_seven_objects']
SIB_LIVED = ['logical_deduction_three_objects', 'logical_deduction_five_objects',
             'tracking_shuffled_objects_three_objects', 'tracking_shuffled_objects_five_objects']
SIB_GROUP = {f: f.rsplit('_', 2)[0] for f in SIB_HELD + SIB_LIVED}


def norm(s):
    return re.sub(r'\s+', ' ', s).strip()


def answer_type(fam, targets):
    if fam == 'word_sorting':
        return 'words'
    if fam == 'dyck_languages':
        return 'dyck'
    if fam in ('object_counting', 'multistep_arithmetic_two'):
        return 'num'
    if all(re.fullmatch(r'\([A-R]\)', t) for t in targets):
        return 'mc'
    return 'bin'


def load_prompt(fam):
    """BBH cot-prompt -> (description, [(q, answer-only target)]). Canary header stripped."""
    txt = open(os.path.join(DATA, 'cot-prompts', fam + '.txt'), encoding='utf-8').read()
    if '-----' in txt:
        txt = txt.split('-----', 1)[1]
    txt = txt.strip('\n')
    blocks = re.split(r'\n\n(?=Q: )', txt)
    desc = blocks[0].strip()
    exs = []
    for b in blocks[1:]:
        q = b[3:].split('\nA: ', 1)[0]
        a = re.findall(r'So the answer is (.*)', b)[-1].strip()
        if a.endswith('.'):
            a = a[:-1]
        exs.append((q.strip(), a.strip()))
    return desc, exs


def main():
    fams = sorted(f[:-5] for f in os.listdir(os.path.join(DATA, 'tasks')))
    assert len(fams) == 27, fams
    items, dropped, dup_report = [], collections.Counter(), {}
    for fam in fams:
        ex = json.load(open(os.path.join(DATA, 'tasks', fam + '.json'), encoding='utf-8'))['examples']
        targets = [e['target'] for e in ex]
        mc_like = sum(bool(re.fullmatch(r'\([A-R]\)', t)) for t in targets) > 0.9 * len(targets)
        typ = 'mc' if mc_like and fam not in ('word_sorting', 'dyck_languages') else answer_type(fam, targets)
        seen, ndup, k = set(), 0, 0
        near = collections.Counter(norm(e['input']).lower() for e in ex)
        for i, e in enumerate(ex):
            n = norm(e['input'])
            if typ == 'mc' and not re.fullmatch(r'\([A-R]\)', e['target']):
                dropped['target_not_an_option_letter'] += 1
                continue
            if n in seen:
                ndup += 1
                dropped['exact_duplicate_input'] += 1
                continue
            seen.add(n)
            items.append(dict(id=f'{fam}#{i}', fam=fam, input=e['input'], target=e['target'].strip(), type=typ))
            k += 1
        dup_report[fam] = dict(n=len(ex), kept=k, exact_dups=ndup,
                               case_insensitive_dups=sum(c - 1 for c in near.values() if c > 1))
    by_fam = collections.defaultdict(list)
    for it in items:
        by_fam[it['fam']].append(it)
    rng = random.Random(SEED)
    singles = [f for f in fams if f not in SIB_GROUP]
    assert len(singles) == 21
    dev = sorted(rng.sample(singles, N_DEV))
    read = sorted([f for f in singles if f not in dev] + SIB_LIVED)
    roles = {}
    for f in dev:
        for it in by_fam[f]:
            roles[it['id']] = 'dev'
    stream_read, left = [], []
    for f in read:
        its = list(by_fam[f])
        random.Random(f'{SEED}-{f}').shuffle(its)
        for it in its[:N_LEFT]:
            roles[it['id']] = 'left_out'
            left.append(it['id'])
        for it in its[N_LEFT:N_LEFT + CAP]:
            roles[it['id']] = 'read'
            stream_read.append(it['id'])
    sib = []
    for f in SIB_HELD:
        its = list(by_fam[f])
        random.Random(f'{SEED}-{f}').shuffle(its)
        for it in its[:N_SIB]:
            roles[it['id']] = 'sibling'
            sib.append(it['id'])
    order = list(stream_read)
    random.Random(SEED).shuffle(order)
    half = len(order) // 2
    first, second = order[:half], order[half:]
    rs = random.Random(SEED + 1)
    rs.shuffle(sib)
    # sibling items at random positions inside the second half
    slots = sorted(rs.randrange(len(second) + 1) for _ in sib)
    merged, si = [], 0
    for pos in range(len(second) + 1):
        while si < len(sib) and slots[si] == pos:
            merged.append(sib[si])
            si += 1
        if pos < len(second):
            merged.append(second[pos])
    events = [dict(t=t, id=i, role=roles[i], half=1) for t, i in enumerate(first)]
    events += [dict(t=len(first) + t, id=i, role=roles[i], half=2) for t, i in enumerate(merged)]
    prompts = {f: load_prompt(f) for f in fams}
    os.makedirs(OUT, exist_ok=True)
    for it in items:
        it['role'] = roles.get(it['id'], 'unused')
        it['group'] = SIB_GROUP.get(it['fam'], it['fam'])
    tmp = os.path.join(OUT, 'items.json.tmp')
    json.dump(dict(items=items, prompts=prompts), open(tmp, 'w'), indent=0)
    os.replace(tmp, os.path.join(OUT, 'items.json'))
    blob = json.dumps(events, sort_keys=True).encode()
    meta = dict(seed=SEED, cap=CAP, n_sib=N_SIB, dev=dev, read=read, sib_held=SIB_HELD, sib_lived=SIB_LIVED, n_events=len(events),
                n_read_events=len(stream_read), n_first_half=len(first), n_sibling_events=len(sib),
                left_out=len(left), dropped=dict(dropped), dup_report=dup_report,
                stream_sha256=hashlib.sha256(blob).hexdigest(),
                per_family_stream={f: sum(1 for e in events if e['id'].split('#')[0] == f) for f in read + SIB_HELD},
                per_family_first_half={f: sum(1 for e in events if e['half'] == 1 and e['id'].split('#')[0] == f)
                                       for f in read},
                dev_items={f: len(by_fam[f]) for f in dev},
                types={f: by_fam[f][0]['type'] for f in fams})
    tmp = os.path.join(OUT, 'stream.json.tmp')
    json.dump(events, open(tmp, 'w'))
    os.replace(tmp, os.path.join(OUT, 'stream.json'))
    json.dump(meta, open(os.path.join(OUT, 'stage0.json'), 'w'), indent=1)
    print(json.dumps({k: meta[k] for k in ('dev', 'read', 'n_events', 'n_read_events', 'n_first_half',
                                           'n_sibling_events', 'dropped', 'stream_sha256')}, indent=1))
    print({f: (d['exact_dups'], d['case_insensitive_dups']) for f, d in dup_report.items() if d['case_insensitive_dups']})
    for f in fams:
        d, exs = prompts[f]
        print(f[:30], '|', d[:60], '|', [a for _, a in exs])


if __name__ == '__main__':
    main()
