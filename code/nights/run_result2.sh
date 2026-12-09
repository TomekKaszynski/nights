#!/bin/sh
# RESULT 2: ten nights kept apart, the right add-on woken by a watcher, against one big night and the plain body
# (Qwen3-0.6B, Big-Bench Hard; the 986 set of 20 jobs and the sealed 553 of 19 jobs).
# usage: sh run_result2.sh report  <work_dir>   no model: the rows recomputed from the shipped answers (seconds)
#        sh run_result2.sh retrain <work_dir>   GPU: the ten long nights (6,966 steps) trained again, read, reported
#        sh run_result2.sh control <work_dir>   GPU: THE CONTROL NOT RUN BY THE LAB: one big night at the same 6,966 steps
# env:   PY        python with torch + transformers + numpy (default: python3)
#        LOCK_CMD  optional prefix for every model step (a machine lock wrapper)
#        NIGHTS_DEVICE / TN_DEVICE  optional device override (default: cuda, else mps, else cpu)
set -e
MODE=${1:?usage: run_result2.sh report|retrain|control <work_dir>}
W=${2:?usage: run_result2.sh report|retrain|control <work_dir>}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
PY=${PY:-python3}
mkdir -p "$W"
W=$(cd "$W" && pwd)
export PYTHONDONTWRITEBYTECODE=1
export BBH_DIR="$W/bbh" IV_OUT="$W/iv_out" NIGHTS_DATA="$W/nights"
# the item set: the same BBH fetch and stage 0 as result 1 (items.json is checked by its sha256 in wt_common.py)
[ -f "$BBH_DIR/.ok" ] || sh "$ROOT/code/fetch_bbh.sh" "$BBH_DIR"
mkdir -p "$IV_OUT"
[ -f "$IV_OUT/items.json" ] || $PY "$ROOT/code/one_night/prep.py" 100 40 > "$W/prep.log"
# the data root: a copy of the shipped id lists, watcher states and answers (outputs are written next to them)
[ -d "$NIGHTS_DATA" ] || cp -R "$ROOT/data/nights" "$NIGHTS_DATA"
RT="$HERE/routed"
TNS="$RT/tennights"
READ20=causal_judgement,date_understanding,dyck_languages,formal_fallacies,geometric_shapes,hyperbaton,logical_deduction_five_objects,logical_deduction_three_objects,movie_recommendation,multistep_arithmetic_two,navigate,object_counting,penguins_in_a_table,reasoning_about_colored_objects,salient_translation_error_detection,snarks,temporal_sequences,tracking_shuffled_objects_five_objects,tracking_shuffled_objects_three_objects,word_sorting

case "$MODE" in
report)
  (cd "$TNS" && $PY tn_report.py > "$W/report_ten_short.txt")              # ten SHORT nights (604 steps in all)
  (cd "$TNS" && $PY tn_long.py tn_report.py > "$W/report_ten_long.txt")    # ten LONG nights (6,966 steps in all)
  (cd "$RT" && $PY rowrun.py dose150 rt_report.py fresh > "$W/report_big_986.txt")   # the one big night, the 986
  (cd "$RT" && $PY sealed_read.py sealed > "$W/report_big_sealed.txt")              # the one big night, the sealed set
  $PY "$HERE/result2_table.py" "$NIGHTS_DATA" | tee "$W/result2.txt"
  ;;
retrain)
  L="$NIGHTS_DATA/routed/tennights/out_long"
  # the shipped reads of the lab's long nights are kept aside, so every answer below is this machine's own
  [ -d "$L/reads_lab" ] || { mv "$L/reads" "$L/reads_lab"; mkdir -p "$L/reads"; }
  for d in 1 2 3 4 5 6 7 8 9 10; do
    [ -f "$L/adapters/alone_d$d.pt" ] && continue
    (cd "$TNS" && $LOCK_CMD $PY tn_long.py tn_night_long.py $d --budget 999999)
  done
  for a in "alone check" "alone 986" "alone sealed" "kept 10 986" "kept 10 sealed"; do
    (cd "$TNS" && $LOCK_CMD $PY tn_long.py tn_read.py $a)
  done
  (cd "$TNS" && $PY tn_long.py tn_report.py > "$W/report_ten_long_retrained.txt")
  $PY "$HERE/result2_table.py" "$NIGHTS_DATA" | tee "$W/result2_retrained.txt"
  ;;
control)
  # rows for the control: the big night's own row inputs, without its answers
  for pair in "dose150 biglong" "sealed biglongsealed"; do
    set -- $pair
    S="$NIGHTS_DATA/routed/rows/$1/out"; D="$NIGHTS_DATA/routed/rows/$2/out"
    if [ ! -d "$D" ]; then
      mkdir -p "$D"
      for f in caps.json caps_amend.json split.json plain_source.json fresh.json check_plain_mine320.jsonl check_plain640.jsonl check_plain1280.jsonl fresh_plain320.jsonl fresh_plain640.jsonl fresh_plain1280.jsonl; do cp "$S/$f" "$D/"; done
    fi
  done
  B="$NIGHTS_DATA/routed/rows/biglong/out"
  [ -f "$B/night_800.pt" ] || (cd "$RT" && $LOCK_CMD $PY rowrun.py biglong --torch_seed 1120 tennights/big_long.py "$B/night_800.pt" --steps 6966)
  (cd "$RT" && $LOCK_CMD $PY rowrun.py biglong run_rt.py habit check check_habit)
  (cd "$RT" && $LOCK_CMD $PY rowrun.py biglong run_rt.py habit fresh fresh_habit --fams $READ20)
  ln -sf "$B/night_800.pt" "$NIGHTS_DATA/routed/rows/biglongsealed/out/night_800.pt"
  (cd "$RT" && $LOCK_CMD $PY rowrun.py biglongsealed run_rt.py habit fresh fresh_habit --fams $READ20)
  C="$W/control_answers"; mkdir -p "$C"
  cp "$B/check_habit.jsonl" "$C/check_habit.jsonl"
  cp "$B/fresh_habit.jsonl" "$C/fresh_habit_986.jsonl"
  cp "$NIGHTS_DATA/routed/rows/biglongsealed/out/fresh_habit.jsonl" "$C/fresh_habit_sealed.jsonl"
  [ -f "$NIGHTS_DATA/routed/tennights/out_long/report.json" ] || (cd "$TNS" && $PY tn_long.py tn_report.py > /dev/null)
  (cd "$TNS" && $PY biglong_table.py "$C") | tee "$W/result2_control.txt"
  ;;
*) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
