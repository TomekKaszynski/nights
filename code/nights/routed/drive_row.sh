#!/bin/sh
# ADDENDUM 2: one row's model steps, one at a time, each through the Mac lock (cpu_lock.py). The frozen scripts run
# unchanged through rowrun.py (the row's own folder). usage: drive_row.sh <row> <stepfile>
#   step line 'NIGHT <timeout s> <adapter file> [rowrun seed options]' = night_rt.py, then night_800.pt -> that adapter
#   any other line = run_rt.py arguments, repeated in 1,200 s holds until nothing is left
# release: PY = python (default python3); LOCK_CMD = optional prefix for every model step (a machine lock wrapper);
# NIGHTS_DATA = the data root (rows/<row>/out live under $NIGHTS_DATA/routed). The lab's version called its own lock as
# 'python3 $LOCK timeout <s> ...'; here 'timeout' is used only if the system has it.
cd "$(dirname "$0")"
PY=${PY:-python3}
RD="${NIGHTS_DATA:?set NIGHTS_DATA}/routed"
TO=""; command -v timeout >/dev/null 2>&1 && TO="timeout"
ROW=$1
while read -r line; do
  [ -z "$line" ] && continue
  set -- $line
  if [ "$1" = "NIGHT" ]; then
    T=$2; AD=$3; shift 3
    if [ ! -f "$RD/rows/$ROW/out/$AD" ]; then
      echo "NIGHT $ROW $AD $(date)"
      $LOCK_CMD ${TO:+$TO $T} $PY rowrun.py $ROW "$@" night_rt.py "$RD/rows/$ROW/out/$AD" 2>&1 | grep -v "Loading\|Consider\|log.append"
      [ -f "$RD/rows/$ROW/out/$AD" ] || { echo "STEP FAILED: night $ROW $(date)"; exit 1; }
    fi
    [ "$AD" = "night_800.pt" ] || ln -sf $AD "$RD/rows/$ROW/out/night_800.pt"
    echo "STEP DONE: NIGHT $ROW $AD $(date)"
    continue
  fi
  n=0
  while [ "$($PY rowrun.py $ROW run_rt.py $line --left 2>/dev/null | tail -1)" != "0" ]; do
    n=$((n + 1))
    [ $n -gt 12 ] && { echo "STEP FAILED (12 holds): $line $(date)"; exit 1; }
    echo "HOLD $n: $ROW $line $(date)"
    $LOCK_CMD ${TO:+$TO 1200} $PY rowrun.py $ROW run_rt.py $line 2>&1 | grep -v "Loading\|it/s\]"
  done
  echo "STEP DONE: $ROW $line $(date)"
done < "$2"
echo "ALL STEPS DONE $ROW $(date)"
