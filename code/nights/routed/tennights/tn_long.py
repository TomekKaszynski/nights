"""READY, NOT RUN: runs a ten-nights script (tn_read.py, tn_report.py) UNCHANGED against the longer nights: tn_common's
folders point at out_long/ (its own plan.json copy, adapters/, reads/), so ALONE and KEPT APART + THE WATCHER read the
longer add-ons with the same frozen read and wake rule. usage: tn_long.py <script.py> [args ...]"""
import os
import runpy
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tn_common as N  # noqa: E402

LONG = os.path.join(N.DROUTED, 'tennights', 'out_long')   # release: under the data root
for d in (LONG, os.path.join(LONG, 'adapters'), os.path.join(LONG, 'reads')):
    os.makedirs(d, exist_ok=True)
if not os.path.exists(os.path.join(LONG, 'plan.json')):
    shutil.copyfile(os.path.join(N.OUT, 'plan.json'), os.path.join(LONG, 'plan.json'))
N.OUT, N.AD, N.RD = LONG, os.path.join(LONG, 'adapters'), os.path.join(LONG, 'reads')
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(os.path.join(HERE, script), run_name='__main__')
