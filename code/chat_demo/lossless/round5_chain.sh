#!/bin/bash
# round 5: three fresh four-compaction talks (1126-1128), then the long talk (1129); each arm in holds under the lock
# release: PY = python (default python3); CHAT_RUNS = the talks folder (default ../runs); the other settings are
# environment variables read by the Python files (BASE_GGUF, NIGHTS_DATA, IV_OUT, LLAMA_CPP_SRC, LLAMA_SERVER, LAMP_DIR, CHAT_LOCK).
cd "$(dirname "$0")"
RUNS=${CHAT_RUNS:-../runs}; mkdir -p "$RUNS"
P=watcher_pick_r5.json
for S in 1126 1127 1128; do
  ./run_arm3.sh s${S}_full full --seed $S --watcher $P --clean --repair \
   && ./clone.sh lossless_full_s$S lossless_nights_s$S && ./run_arm3.sh s${S}_nights nights --seed $S --watcher $P --clean --repair
  ./run_arm3.sh s${S}_summary summary --seed $S
  ./run_arm3.sh s${S}_nothing nothing --seed $S
  echo "seed $S done $(date '+%T')" >> $RUNS/round5_chain.txt
done
./run_arm3.sh s1129_full full --seed 1129 --stretches 10 --watcher $P --clean --repair
./run_arm3.sh s1129_summary summary --seed 1129 --stretches 10
echo "ROUND5 DONE $(date '+%T')" >> $RUNS/round5_chain.txt
