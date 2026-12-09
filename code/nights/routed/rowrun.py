"""Run a FROZEN script (run_rt.py, night_rt.py, rt_report.py, ...) unchanged for one ROW of ADDENDUM 2, by pointing the
frozen code's one folder setting (rt_common.OUT) at the row's own folder rows/<row>/out, and (only when asked, for a
night) its order seed (rt_common.SEED) and torch's seed (the add-on's random start; seed 1's night left it unseeded).
No frozen file is edited: their sha256 stay those in out/FREEZE.txt.
usage: rowrun.py <row> [--seed N] [--torch_seed N] <script.py> [args ...]"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rt_common as R  # noqa: E402


def main():
    a = sys.argv[1:]
    row = a.pop(0)
    seed = tseed = None
    while a and a[0].startswith('--'):
        k, v = a.pop(0), a.pop(0)
        if k == '--seed':
            seed = int(v)
        elif k == '--torch_seed':
            tseed = int(v)
        else:
            raise SystemExit(f'unknown {k}')
    R.OUT = os.path.join(R.C.DATA, 'routed', 'rows', row, 'out')   # release: under the data root
    assert os.path.isdir(R.OUT), R.OUT
    if seed is not None:
        R.SEED = seed
    if tseed is not None:
        import torch
        torch.manual_seed(tseed)
    script = a.pop(0)
    sys.argv = [script] + a
    runpy.run_path(os.path.join(HERE, script), run_name='__main__')


if __name__ == '__main__':
    main()
