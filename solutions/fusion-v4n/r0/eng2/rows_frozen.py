"""Extract or verify the frozen engine-2 modules (casmi_engine, pv, pv_fp, eng_runner) of the MIDX base notebook, byte for byte.

Source chain: reference/midx/<base>.ipynb -> outer code cell holding `FROZEN_B64 = '...'` -> base64 -> the embedded
pipeline notebook (JSON) -> its code cell 32 (0-based; "cell 33" counting from 1) -> the `ENG_FILES = {...}` dict
literal (pv.py, pv_fp.py, casmi_engine.py) and the `eng_runner.py` string written beside them. The pipeline writes each
string with `open(path, 'w').write(src)` on Linux, so the file bytes are `src.encode('utf-8')`.

    python solutions/fusion-v4n/r0/eng2/rows_frozen.py extract [--nb NOTEBOOK]   # (re)write frozen/*.py
    python solutions/fusion-v4n/r0/eng2/rows_frozen.py verify  [--nb NOTEBOOK]   # exit 1 on any difference
"""
import argparse
import ast
import base64
import glob
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN_DIR = os.path.join(HERE, 'frozen')
SOL = os.path.dirname(os.path.dirname(HERE))
REF_GLOB = os.path.join(SOL, 'reference', 'midx', '*.ipynb')
ENG_CELL = 32
NAMES = ('casmi_engine.py', 'pv.py', 'pv_fp.py', 'eng_runner.py')
_B64 = re.compile(r"^FROZEN_B64 = '([A-Za-z0-9+/=]+)'$", re.M)
_RUNNER = "open(os.path.join(ENG_DIR, 'eng_runner.py'), 'w').write("


def _src(cell):
    s = cell['source']
    return ''.join(s) if isinstance(s, list) else s


def reference_notebook():
    """Path of the stored base notebook, or None when it is not in the checkout."""
    hits = sorted(glob.glob(REF_GLOB))
    return hits[0] if hits else None


def payload(nb_path):
    """{file name: bytes} of the frozen engine files embedded in the base notebook."""
    nb = json.load(open(nb_path, encoding='utf-8'))
    hits = [m for c in nb['cells'] if c['cell_type'] == 'code' for m in _B64.finditer(_src(c))]
    if len(hits) != 1:
        raise ValueError(f'{nb_path}: expected one FROZEN_B64 literal, found {len(hits)}')
    frozen = json.loads(base64.b64decode(hits[0].group(1)))
    cell = _src(frozen['cells'][ENG_CELL])
    eng = [ln for ln in cell.split('\n') if ln.startswith('ENG_FILES = ')]
    run = [ln for ln in cell.split('\n') if ln.startswith(_RUNNER)]
    if len(eng) != 1 or len(run) != 1:
        raise ValueError(f'frozen cell {ENG_CELL}: ENG_FILES lines {len(eng)}, eng_runner lines {len(run)}')
    files = ast.literal_eval(eng[0][len('ENG_FILES = '):])
    files['eng_runner.py'] = ast.literal_eval(run[0][len(_RUNNER):-1])
    if set(files) != set(NAMES):
        raise ValueError(f'unexpected engine files {sorted(files)}')
    return {k: v.encode('utf-8') for k, v in files.items()}


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def verify(nb_path):
    """[] when every frozen/*.py equals the payload, else a list of differing names."""
    want = payload(nb_path)
    bad = []
    for n in NAMES:
        p = os.path.join(FROZEN_DIR, n)
        if not os.path.exists(p) or open(p, 'rb').read() != want[n]:
            bad.append(n)
    return bad


def extract(nb_path):
    os.makedirs(FROZEN_DIR, exist_ok=True)
    out = {}
    for n, b in payload(nb_path).items():
        with open(os.path.join(FROZEN_DIR, n), 'wb') as f:
            f.write(b)
        out[n] = sha256(b)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=('extract', 'verify'))
    ap.add_argument('--nb', default=None)
    a = ap.parse_args(argv)
    nb = a.nb or reference_notebook()
    if nb is None:
        raise SystemExit(f'no base notebook at {REF_GLOB}; pass --nb')
    if a.cmd == 'extract':
        for n, h in extract(nb).items():
            print(f'{h}  {n}')
    else:
        bad = verify(nb)
        print('frozen modules equal the payload' if not bad else f'DIFFERENT: {bad}')
        sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
