#!/bin/bash
# round 6, control 2: the told-only talk (seed 1130), its arms in holds under the shared lock
# release: PY = python (default python3); CHAT_RUNS = the talks folder (default ../runs); the other settings are
# environment variables read by the Python files (BASE_GGUF, NIGHTS_DATA, IV_OUT, LLAMA_CPP_SRC, LLAMA_SERVER, LAMP_DIR, CHAT_LOCK).
cd "$(dirname "$0")"
RUNS=${CHAT_RUNS:-../runs}; mkdir -p "$RUNS"
P=watcher_pick_r5.json
./run_arm3.sh s1130_full full --seed 1130 --told_only --watcher $P --clean --repair \
 && ./clone2.sh lossless_full_s1130 lossless_nights_s1130 53 && ./run_arm3.sh s1130_nights nights --seed 1130 --told_only --watcher $P --clean --repair
./run_arm3.sh s1130_summary summary --seed 1130 --told_only
./run_arm3.sh s1130_nothing nothing --seed 1130
echo "ROUND6 TALK DONE $(date '+%T')" >> $RUNS/round6_chain.txt
