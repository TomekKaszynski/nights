#!/bin/sh
# RESULT 3: THE FAST PATH. One night's add-on (day 6 of the ten nights: temporal_sequences + tracking five objects,
# 64 steps on 256 lessons of public questions and their public answers) -> a PEFT folder -> a GGUF adapter (llama.cpp's
# own convert_lora_to_gguf.py) -> llama-server with the add-on loaded beside the public 8-bit Qwen3-0.6B.
# Reads: 20 temporal_sequences items plain and with the add-on, beside what torch answered (eng_step1.py); tokens a
# second with the add-on asleep and awake (eng_speed.py).
# usage: sh run_result3.sh <work_dir>
# env:   PY            python with torch + transformers + safetensors (default: python3)
#        LLAMA_CPP_SRC a llama.cpp source tree (for convert_lora_to_gguf.py and its gguf-py); the lab: cd644c395
#        LLAMA_SERVER  the llama-server binary (default: llama-server on PATH)
#        BASE_GGUF     Qwen3-0.6B-Q8_0.gguf from Qwen/Qwen3-0.6B-GGUF (sha256 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031);
#                      if unset it is downloaded into <work_dir> (639 MB)
#        LOCK_CMD      optional prefix for the model steps (a machine lock wrapper)
set -e
W=${1:?usage: run_result3.sh <work_dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PY=${PY:-python3}
mkdir -p "$W"
W=$(cd "$W" && pwd)
export PYTHONDONTWRITEBYTECODE=1 PY
export BBH_DIR="$W/bbh" IV_OUT="$W/iv_out" NIGHTS_DATA="$W/nights" FAST_OUT="$W/fast"
[ -n "$LLAMA_CPP_SRC" ] || { echo "set LLAMA_CPP_SRC to a llama.cpp source tree" >&2; exit 1; }
[ -f "$BBH_DIR/.ok" ] || sh "$ROOT/code/fetch_bbh.sh" "$BBH_DIR"
mkdir -p "$IV_OUT" "$FAST_OUT"
[ -f "$IV_OUT/items.json" ] || $PY "$ROOT/code/one_night/prep.py" 100 40 > "$W/prep.log"
[ -d "$NIGHTS_DATA" ] || cp -R "$ROOT/data/nights" "$NIGHTS_DATA"
if [ -z "$BASE_GGUF" ]; then
  BASE_GGUF="$W/Qwen3-0.6B-Q8_0.gguf"
  [ -f "$BASE_GGUF" ] || curl -sSfL -o "$BASE_GGUF" https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf
fi
if command -v shasum >/dev/null 2>&1; then got=$(shasum -a 256 "$BASE_GGUF" | cut -d' ' -f1); else got=$(sha256sum "$BASE_GGUF" | cut -d' ' -f1); fi
[ "$got" = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031" ] || echo "note: the base GGUF is not the lab's file ($got)"
export BASE_GGUF
AD="$NIGHTS_DATA/routed/tennights/out/adapters/alone_d6.pt"
# 1. the night (a fresh add-on, the ten nights' recipe for day 6)
T0=$(date +%s)
[ -f "$AD" ] || (cd "$HERE/../nights/routed/tennights" && $LOCK_CMD $PY tn_night.py alone 6)
T1=$(date +%s)
# 2. add-on -> PEFT -> GGUF
$PY "$HERE/export_peft.py" "$AD" "$FAST_OUT/alone_d6" Qwen/Qwen3-0.6B --gguf | tee "$FAST_OUT/convert.txt"
T2=$(date +%s)
export ADAPTER_GGUF="$FAST_OUT/alone_d6/adapter.gguf"
# 3. through the engine: plain and add-on on 20 items, beside torch; then the speed
$LOCK_CMD $PY "$HERE/eng_step1.py" | tee "$FAST_OUT/step1.txt"
$LOCK_CMD $PY "$HERE/eng_speed.py" "$BASE_GGUF" "$ADAPTER_GGUF" "$FAST_OUT/speed.json" | tail -1 | tee "$FAST_OUT/speed.txt"
NS=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['sec'])" "$AD.json" 2>/dev/null || echo "?")
echo "night: $NS s of training (wall time with any lock wait: $((T1 - T0)) s; 0 if the add-on existed); convert: $((T2 - T1)) s" | tee "$FAST_OUT/times.txt"
