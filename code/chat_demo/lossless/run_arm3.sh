#!/bin/bash
# one arm to its end: holds of <= 9 min (+ a night), 20 s apart; stops on any exit other than 75.  run_arm3.sh <log name> <arm> [args]
# release: PY = python (default python3); CHAT_RUNS = the talks folder (default ../runs); the other settings are
# environment variables read by the Python files (BASE_GGUF, NIGHTS_DATA, IV_OUT, LLAMA_CPP_SRC, LLAMA_SERVER, LAMP_DIR, CHAT_LOCK).
LOG=$1; shift
PY=${PY:-python3}
cd "$(dirname "$0")"
TO=""; command -v timeout >/dev/null 2>&1 && TO="timeout"
RUNS=${CHAT_RUNS:-../runs}; mkdir -p "$RUNS"
while true; do
  ${TO:+$TO 3600} $PY lossless.py "$@" >> $RUNS/${LOG}_stdout.txt 2>&1
  rc=$?
  echo "$(date '+%F %T') ${LOG} hold rc=$rc" >> $RUNS/${LOG}_stdout.txt
  [ $rc -eq 75 ] || exit $rc
  sleep 20
done
