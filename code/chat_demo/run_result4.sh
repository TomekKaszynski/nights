#!/bin/sh
# RESULT 4 (A DEMO ON A HOME-MADE TEST): a chat whose night fires by itself at each compaction. Qwen3-0.6B talks through
# llama-server; at each compaction the turns go to a store on disk word for word and a night trains one new add-on
# (kept apart) on the corrected answers and on practice questions and answers the model writes itself; an open
# sentence model (all-MiniLM-L6-v2, 90 MB) is the lamp that finds the stored moment for a new question.
# The talk is made by code from a seed: 24 details (code words and 3-digit numbers), each told once, asked once and
# corrected; fillers until the chat's 4,000-token threshold forces a compaction; 4 compactions; then the questions in
# the same words and in changed words, and 8 never-told items.
# usage: sh run_result4.sh <work_dir> [seed]       (the lab's round 5 used seeds 1126, 1127, 1128)
# env:   PY, LLAMA_CPP_SRC, LLAMA_SERVER, BASE_GGUF as in code/fast_path/run_result3.sh; LAMP_DIR (default: the hub id)
set -e
W=${1:?usage: run_result4.sh <work_dir> [seed]}
S=${2:-1126}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
export PY=${PY:-python3}
mkdir -p "$W"
W=$(cd "$W" && pwd)
export PYTHONDONTWRITEBYTECODE=1
export BBH_DIR="$W/bbh" IV_OUT="$W/iv_out" NIGHTS_DATA="$W/nights" CHAT_RUNS="$W/runs" CHAT_LOCK="$W/chat.lock"
[ -n "$LLAMA_CPP_SRC" ] || { echo "set LLAMA_CPP_SRC to a llama.cpp source tree" >&2; exit 1; }
[ -n "$BASE_GGUF" ] || { echo "set BASE_GGUF to Qwen3-0.6B-Q8_0.gguf (see code/fast_path/run_result3.sh)" >&2; exit 1; }
export BASE_GGUF
[ -f "$BBH_DIR/.ok" ] || sh "$ROOT/code/fetch_bbh.sh" "$BBH_DIR"
mkdir -p "$IV_OUT" "$CHAT_RUNS"
[ -f "$IV_OUT/items.json" ] || $PY "$ROOT/code/one_night/prep.py" 100 40 > "$W/prep.log"
[ -d "$NIGHTS_DATA" ] || cp -R "$ROOT/data/nights" "$NIGHTS_DATA"
L="$HERE/lossless"
P=watcher_pick_r5.json
# the four arms of one talk (as the lab's round5_chain.sh): nights + lamp + disk; nights + lamp (no disk); her own
# summary (the usual harness); nothing kept
bash "$L/run_arm3.sh" s${S}_full full --seed $S --watcher $P --clean --repair
bash "$L/clone.sh" lossless_full_s$S lossless_nights_s$S
bash "$L/run_arm3.sh" s${S}_nights nights --seed $S --watcher $P --clean --repair
bash "$L/run_arm3.sh" s${S}_summary summary --seed $S
bash "$L/run_arm3.sh" s${S}_nothing nothing --seed $S
# the control (the lab's round 6): on the same store and add-ons, (a) the clean call with the add-on, (b) the stored
# answer by look-up, no model call, (c) the stored pair in view of the plain body, (d) the pair in view + the add-on
(cd "$L" && $PY control1.py $S) | tee "$W/control_s$S.txt"
echo "answers: $CHAT_RUNS/lossless_*_s$S/answers.jsonl; control: $CHAT_RUNS/lossless_control1_summary_s$S.json"
