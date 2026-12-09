#!/bin/bash
# clone a finished talk for a questions-only arm: clone2.sh <source run> <new run> <index of the questions action>
# release: PY = python (default python3); CHAT_RUNS = the talks folder (default ../runs); the other settings are
# environment variables read by the Python files (BASE_GGUF, NIGHTS_DATA, IV_OUT, LLAMA_CPP_SRC, LLAMA_SERVER, LAMP_DIR, CHAT_LOCK).
set -e
R=${CHAT_RUNS:-$(cd "$(dirname "$0")/.." && pwd)/runs}
[ -e $R/$2 ] && { echo "$2 exists already"; exit 1; }
grep -q "done |" $R/$1/transcript.txt
cp -R $R/$1 $R/$2
rm $R/$2/answers.jsonl
${PY:-python3} - "$R/$2/progress.json" "$1" "$3" <<'PY'
import json, sys
p = sys.argv[1]; g = json.load(open(p)); g['next'] = int(sys.argv[3]); g['notes'].append(f'cloned from {sys.argv[2]} after its talk; only the questions asked again')
json.dump(g, open(p, 'w'), indent=1)
PY
echo "=== $(date '+%F %T') | cloned from $1's talk; the questions follow" >> $R/$2/transcript.txt
