"""TEACHER WORDS (card ../../CARD_TEACHER_WORDS_1120.md): the $0 preparation, no model.
Writes teacher/out/lessons.json (every night's training pairs), read_ids.json (the 500 read items), gate_ids.json.
A lesson = the public question (items.json 'input') + the open model's own plain-arm answer BYTE FOR BYTE ('out', raw)
or the bare right answer from the public key ('target'). No text of ours goes into a lesson."""
import hashlib
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# release: every path is an argument (environment variable); see run_result1.sh
IV_OUT = os.environ.get('IV_OUT', os.path.join(HERE, 'out'))          # items.json (made by prep.py)
RT = os.environ.get('IDS_DIR', os.path.join(HERE, 'ids'))             # fresh.json, sealed.json (id lists)
OUT = os.environ.get('TEACH_OUT', os.path.join(HERE, 'teach_out'))    # this result's work folder
BOX = os.environ.get('TEACHER_ANSWERS', os.path.join(HERE, 'teacher_answers'))  # out_<body>/arm_A400_cap1024.jsonl


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def rows(name):
    p = os.path.join(BOX, name, 'arm_A400_cap1024.jsonl')
    return {r['id']: r for r in (json.loads(l) for l in open(p))}, sha(p)


def save(name, obj):
    p = os.path.join(OUT, name)
    with open(p + '.tmp', 'w') as f:
        json.dump(obj, f, indent=1)
    os.replace(p + '.tmp', p)


def main():
    os.makedirs(OUT, exist_ok=True)
    items = {it['id']: it for it in json.load(open(os.path.join(IV_OUT, 'items.json')))['items']}
    r8, h8 = rows('out_8b')
    r6, h6 = rows('out_06b')
    r17, h17 = rows('out_17b')
    r4, h4 = rows('out_4b')
    assert set(r8) == set(r6) == set(r17) == set(r4) and len(r8) == 400
    ids = sorted(r8)
    right8 = [i for i in ids if r8[i]['right']]
    both = [i for i in right8 if r6[i]['right']]
    all3 = [i for i in ids if r8[i]['right'] and r4[i]['right'] and r17[i]['right']]
    assert (len(right8), len(both), len(all3)) == (323, 148, 188), (len(right8), len(both), len(all3))

    def L(src, idl):
        return [dict(id=i, q=items[i]['input'], a=src[i]['out']) for i in idl]
    arms = {
        'T323': L(r8, right8),
        'B323': [dict(id=i, q=items[i]['input'], a=items[i]['target']) for i in right8],
        'T148': L(r8, both),
        'O148': L(r6, both),
        'T8_188': L(r8, all3),
        'T4_188': L(r4, all3),
        'T17_188': L(r17, all3),
    }
    for k, v in arms.items():
        for x in v:
            assert isinstance(x['a'], str) and x['a'], (k, x['id'])
    save('lessons.json', dict(
        rule='a lesson = items.json input (the public BBH question) + the open model\'s plain-arm answer byte for byte '
             '(box_home/<body>/arm_A400_cap1024.jsonl "out", raw, right rows only) or, for B323, the public key\'s '
             'target. Train prompt = the night code\'s user turn "Q: <question>" (Qwen chat template, thinking off).',
        sources={'out_8b': h8, 'out_06b': h6, 'out_17b': h17, 'out_4b': h4,
                 'items.json': sha(os.path.join(IV_OUT, 'items.json'))},
        counts={k: len(v) for k, v in arms.items()}, arms=arms))

    # THE READ: a seeded 400 of the 986 fresh items (20 a job) + the 100 seven-object fresh items
    fresh = json.load(open(os.path.join(RT, 'fresh.json')))
    sealed = json.load(open(os.path.join(RT, 'sealed.json')))
    sealed_ids = {i for f in sealed['sealed'] for i in sealed['sealed'][f]}
    read = []
    for fam in fresh['read_families']:
        pool = sorted(fresh['fresh'][fam])
        read += random.Random(f'1120-teacher-read-{fam}').sample(pool, 20)
    seven = [i for fam in fresh['sibling_families'] for i in sorted(fresh['fresh'][fam])]
    assert len(read) == 400 and len(seven) == 100 and len(set(read + seven)) == 500
    lesson_ids = {x['id'] for v in arms.values() for x in v} | set(ids)
    assert not (set(read + seven) & sealed_ids), 'a sealed id in the read'
    assert not (set(read + seven) & lesson_ids), 'a lesson id in the read'
    assert all(items[i]['role'] == 'unused' for i in read + seven)
    save('read_ids.json', dict(
        rule='per read job: fresh.json ids sorted, random.Random("1120-teacher-read-<job>").sample(_, 20); '
             'plus all 100 seven-object fresh ids. Asserted: no id in sealed.json, no lesson id, all role "unused".',
        fresh_sha=sha(os.path.join(RT, 'fresh.json')), sealed_sha=sha(os.path.join(RT, 'sealed.json')),
        read400=read, seven100=seven))

    gate = {'323': random.Random('1120-teacher-gate-323').sample(right8, 40),
            '148': random.Random('1120-teacher-gate-148').sample(both, 40),
            '188': random.Random('1120-teacher-gate-188').sample(all3, 40)}
    plain_beside = {g: dict(right=sum(r6[i]['right'] for i in v), n=len(v)) for g, v in gate.items()}
    save('gate_ids.json', dict(rule='random.Random("1120-teacher-gate-<group>").sample(the night\'s own ids, 40)',
                               gate=gate, plain_beside_from_out_06b=plain_beside))
    print(json.dumps(dict(counts={k: len(v) for k, v in arms.items()}, read=len(read), seven=len(seven),
                          plain_beside=plain_beside)))


if __name__ == '__main__':
    sys.exit(main())
