"""STEP 1: ONE ADD-ON THROUGH THE ENGINE (Qwen3-0.6B). The ten nights' temporal_sequences add-on (alone_d6.pt; torch:
plain 23.8 / with it 100.0), converted by llama.cpp's own convert_lora_to_gguf.py, loaded into llama-server on the
public 8-bit Qwen3-0.6B file; the first 20 temporal_sequences items of the fresh read set, the routed read's form
(chain-of-thought prompt in her template, thinking off, greedy; cap 640 plain, 320 with the add-on), the lab's reader.
Beside each: what torch said on the same item (routed/out/fresh_plain640.jsonl; tennights/out/reads/alone_986.jsonl).
Writes FAST_OUT/step1.json. One short hold."""
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'nights'))   # release: wt_common.py (NIGHTS_DATA, IV_OUT)
sys.path.insert(0, HERE)
import wt_common as C  # noqa: E402
import llama_srv as L  # noqa: E402

ROUTED = os.path.join(C.DATA, 'routed')                     # release: the data root (NIGHTS_DATA)
MODEL = os.environ['BASE_GGUF']                             # release: Qwen3-0.6B-Q8_0.gguf (Qwen/Qwen3-0.6B-GGUF)
ADAPTER = os.environ['ADAPTER_GGUF']                        # release: the night's add-on as GGUF (export_peft.py --gguf)
FOUT = os.environ.get('FAST_OUT', HERE)                     # release: where step1.json and the server log go


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
    items, _ = C.load_items()
    ids = json.load(open(os.path.join(ROUTED, 'out', 'fresh.json')))['fresh']['temporal_sequences'][:20]
    tp = {r['id']: r for r in C.read_jsonl(os.path.join(ROUTED, 'out', 'fresh_plain640.jsonl'))}
    th = {r['id']: r for r in C.read_jsonl(os.path.join(ROUTED, 'tennights', 'out', 'reads', 'alone_986.jsonl'))}
    # --cache-ram 0: the server's RAM prompt cache is NOT keyed by the adapters: with it on (first run, step1_ramcache_on.json)
    # a prompt read plain was restored for the add-on arm and only its last token was read with the add-on (prompt_n = 1)
    s = L.Server(MODEL, loras=[ADAPTER], ctx=8192, log=os.path.join(FOUT, 'step1_server.log'), extra=('--cache-ram', '0'))
    rep = dict(written=C.now(), server_extra=['--cache-ram', '0'], model=os.path.basename(MODEL), adapter=ADAPTER, server_start_sec=s.start_sec,
               lora_list=s.get('/lora-adapters'), rows=[])
    try:
        for arm, on, cap in (('plain', None, 640), ('addon', 0, 320)):
            for i in ids:
                it = items[i]
                r = s.complete(C.chat(tok, C.user_cot_A(it)), cap, lora_on=on)
                p = C.extract_cot(r['content'], it)
                t = r.get('timings', {})
                torch_row = (tp if arm == 'plain' else th).get(i)
                rep['rows'].append(dict(arm=arm, id=i, target=it['target'], out=r['content'], pred=p, right=C.is_right(p, it),
                                        n=r.get('tokens_predicted'), stop=r.get('stop_type'),
                                        prompt_n=t.get('prompt_n'), prompt_tps=t.get('prompt_per_second'),
                                        gen_tps=t.get('predicted_per_second'), wall=r['wall_sec'],
                                        torch_pred=torch_row and torch_row.get('pred'), torch_right=torch_row and torch_row.get('right')))
                print(arm, i, p, C.is_right(p, it), r.get('tokens_predicted'), t.get('predicted_per_second'), flush=True)
    finally:
        s.stop()
    for arm in ('plain', 'addon'):
        rs = [r for r in rep['rows'] if r['arm'] == arm]
        gen = [r['gen_tps'] for r in rs if r['gen_tps'] and (r['n'] or 0) >= 8]
        rep[arm] = dict(right=sum(r['right'] for r in rs), of=len(rs), torch_right=sum(bool(r['torch_right']) for r in rs),
                        same_pred_as_torch=sum(r['pred'] == r['torch_pred'] for r in rs),
                        mean_tokens=round(sum(r['n'] or 0 for r in rs) / len(rs), 1),
                        gen_tok_per_sec_median=sorted(gen)[len(gen) // 2] if gen else None,
                        prompt_tok_per_sec_median=sorted(r['prompt_tps'] for r in rs if r['prompt_tps'])[len(rs) // 2])
    json.dump(rep, open(os.path.join(FOUT, 'step1.json'), 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: rep[k] for k in ('plain', 'addon', 'server_start_sec', 'lora_list')}), flush=True)


if __name__ == '__main__':
    main()
