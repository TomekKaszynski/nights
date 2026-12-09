#!/bin/sh
# RESULT 1: one night on an open 8B's worked answers, read on 400 public Big-Bench Hard questions.
# Arms: plain Qwen3-0.6B; T323 (a LoRA night on Qwen3-8B's 323 right worked answers); B323 (the same 323 questions
# with the bare right answer from the public key). Each night: 162 optimiser steps of 8 lessons.
# usage: sh run_result1.sh <work_dir>
# env:   PY        python with torch + transformers (default: python3)
#        LOCK_CMD  optional prefix for every model step (e.g. a machine lock wrapper)
#        T_HOLD    optional: seconds a model step may hold before it saves and comes back (exit 75); default: no limit
# Every model step is resumable: run the same command again after a stop.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
W=${1:?usage: run_result1.sh <work_dir>}
PY=${PY:-python3}
mkdir -p "$W"
W=$(cd "$W" && pwd)
export BBH_DIR="$W/bbh" IV_OUT="$W/iv_out" TEACH_OUT="$W/teach_out"
export IDS_DIR="$ROOT/data/ids" TEACHER_ANSWERS="$ROOT/data/teacher_answers"
export T_HOLD=${T_HOLD:-100000000}
export PYTHONDONTWRITEBYTECODE=1
[ -f "$BBH_DIR/.ok" ] || sh "$ROOT/code/fetch_bbh.sh" "$BBH_DIR"
mkdir -p "$IV_OUT" "$TEACH_OUT"
# the item set (the lab's stage 0 with its arguments 100 40): items.json, stream.json, stage0.json
[ -f "$IV_OUT/items.json" ] || $PY "$HERE/prep.py" 100 40 > "$W/prep.log"
# the lessons (T323, B323 and the other arms of the teacher study), the 500 read ids, the gate ids; no model
[ -f "$TEACH_OUT/lessons.json" ] || $PY "$HERE/t_prep.py"

step() {
  while :; do
    rc=0
    $LOCK_CMD $PY "$HERE/t_main.py" "$@" || rc=$?
    if [ $rc -eq 75 ]; then sleep 20; continue; fi
    return $rc
  done
}
[ -f "$TEACH_OUT/memgate.json" ] || step memgate   # one optimiser step on the 8 longest lessons: the memory path
step train T323 162
step train B323 162
step read plain 0
step read T323 162
step read B323 162
$PY "$HERE/t_report.py" read | tee "$W/result1.txt"
