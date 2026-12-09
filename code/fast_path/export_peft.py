"""An add-on of the lab (word_table/lora.py layout '{block}.{part}.{matrix}.A|B', the 0.6B's seven matrices or the
0.8B's slots) -> a PEFT folder (adapter_config.json + adapter_model.safetensors) that llama.cpp's own
convert_lora_to_gguf.py takes -> a GGUF adapter (to_gguf). No model is loaded: only the add-on and the base's config.
  PY export_peft.py <addon.pt> <out_dir> <base: Qwen/Qwen3-0.6B | Qwen/Qwen3.5-0.8B> [--gguf]"""
import json
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
# release: LLAMA_CPP_SRC = a llama.cpp source tree (the lab used commit cd644c39545aac3dca63261f99a9bfc35956cb25);
# PY = the python that runs its convert_lora_to_gguf.py (default: this one)
SRC = os.environ.get('LLAMA_CPP_SRC', os.path.join(HERE, 'llama.cpp'))
PY = os.environ.get('PY', sys.executable)
PREFIX = {'Qwen/Qwen3-0.6B': 'model.layers', 'Qwen/Qwen3.5-0.8B': 'model.language_model.layers'}


def snapshot(model_id):
    if os.environ.get('BASE_SNAPSHOT'):   # release: the base model's folder (config + weights), if not in the HF cache
        return os.environ['BASE_SNAPSHOT']
    cache = os.environ.get('HF_HUB_CACHE', os.path.expanduser('~/.cache/huggingface/hub'))
    root = os.path.join(cache, f"models--{model_id.replace('/', '--')}", 'snapshots')
    snaps = sorted(os.listdir(root))
    return os.path.join(root, snaps[-1])


def to_peft(addon, out_dir, base, r=16, alpha=32):
    from safetensors.torch import save_file
    sd = torch.load(addon, map_location='cpu')
    os.makedirs(out_dir, exist_ok=True)
    pre = PREFIX[base]
    tensors, targets = {}, set()
    for k, v in sd.items():
        mod, ab = k.rsplit('.', 1)
        blk, part = mod.split('.', 1)
        targets.add(part.split('.')[-1])
        name = f'base_model.model.{pre}.{blk}.{part}.lora_{ab}.weight'
        tensors[name] = v.float().contiguous()
        if ab == 'A':
            assert v.shape[0] == r, (k, v.shape)
        else:
            assert v.shape[1] == r, (k, v.shape)
    save_file(tensors, os.path.join(out_dir, 'adapter_model.safetensors'))
    cfg = dict(base_model_name_or_path=base, peft_type='LORA', task_type='CAUSAL_LM', r=r, lora_alpha=alpha,
               lora_dropout=0.0, bias='none', fan_in_fan_out=False, target_modules=sorted(targets),
               source=os.path.basename(addon))
    json.dump(cfg, open(os.path.join(out_dir, 'adapter_config.json'), 'w'), indent=1)
    return len(tensors) // 2, sorted(targets)


def to_gguf(peft_dir, base, out_file, outtype='f16'):
    env = dict(os.environ, HF_HUB_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    t0 = time.time()
    p = subprocess.run([PY, os.path.join(SRC, 'convert_lora_to_gguf.py'), '--base', snapshot(base), '--outfile', out_file,
                        '--outtype', outtype, peft_dir], env=env, capture_output=True, text=True)
    return p.returncode, round(time.time() - t0, 2), (p.stdout + p.stderr)[-3000:]


if __name__ == '__main__':
    addon, out_dir, base = sys.argv[1:4]
    n, targets = to_peft(addon, out_dir, base)
    print('peft', n, 'matrices', targets, flush=True)
    if '--gguf' in sys.argv:
        out = os.path.join(out_dir, 'adapter.gguf')
        rc, sec, log = to_gguf(out_dir, base, out)
        print('gguf rc', rc, sec, 's', out, flush=True)
        print(log)
