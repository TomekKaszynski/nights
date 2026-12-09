"""Tokens a second through llama-server, add-on asleep and awake: 3 public prompts, 256 tokens written each (end mark
ignored so the count is fixed), greedy. usage: eng_speed.py <model.gguf> <adapter.gguf> <out.json> [hf tokenizer id]"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'nights'))   # release: wt_common.py (NIGHTS_DATA, IV_OUT)
sys.path.insert(0, HERE)
import wt_common as C  # noqa: E402
import llama_srv as L  # noqa: E402


def main():
    model, adapter, out = sys.argv[1:4]
    tid = sys.argv[4] if len(sys.argv) > 4 else 'Qwen/Qwen3-0.6B'
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tid)
    items, _ = C.load_items()
    ids = sorted(i for i, it in items.items() if it['fam'] == 'date_understanding' and it['role'] == 'unused')[:3]
    s = L.Server(model, loras=[adapter], ctx=8192, log=out + '.server.log', extra=('--cache-ram', '0'))
    rows = []
    try:
        for on in (None, 0, None, 0):
            for i in ids:
                r = s.complete(C.chat(tok, C.user_cot_A(items[i])), 256, lora_on=on, ignore_eos=True)
                t = r['timings']
                rows.append(dict(addon=on is not None, id=i, n=t['predicted_n'], gen_tps=round(t['predicted_per_second'], 1),
                                 prompt_n=t['prompt_n'], prompt_tps=round(t['prompt_per_second'], 1)))
                print(rows[-1], flush=True)
    finally:
        s.stop()
    rep = dict(written=C.now(), model=model, adapter=adapter, rows=rows)
    for a in (False, True):
        g = sorted(r['gen_tps'] for r in rows if r['addon'] == a)
        p = sorted(r['prompt_tps'] for r in rows if r['addon'] == a and r['prompt_n'] > 50)
        rep['addon_awake' if a else 'addon_asleep'] = dict(gen_tok_per_sec_median=g[len(g) // 2], prompt_tok_per_sec_median=p[len(p) // 2] if p else None)
    json.dump(rep, open(out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    main()
