"""Apply the pre-registered Gate 1 to a base (official GLACIER) and a fine-tuned score run; exit 0 on PASS, 1 on FAIL.

Usage: gate1.py --base RUN --ft RUN [--panels-dir DIR] [--out DIR] [--n-boot 10000] [--seed 2026]
RUN directories are fmadapt.score outputs (<panel>.scores.parquet, optional .swap.scores / .spec_scores). np_b and
holdout_b are required, xinst_a is reported when both runs have it. Writes <out>/gate1.json, <out>/gate1.md and
<out>/gate1.manifest.json (default out: the ft run, whose manifest.json belongs to fmadapt.score) and prints the table
plus a final `GATE1: PASS|FAIL (...)` line.
"""
import argparse
import json
import os
import sys
import time

import pandas as pd
import paths
from fmadapt import gate
from fmadapt.score import load_panel

PANELS = ('np_b', 'holdout_b', 'xinst_a')


def read_runs(run, suffix):
    """{panel: frame} for the <panel>.<suffix>.parquet files present in a run directory."""
    out = {}
    for p in PANELS:
        path = os.path.join(run, f'{p}.{suffix}.parquet')
        if os.path.exists(path):
            out[p] = pd.read_parquet(path)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--base', required=True)
    ap.add_argument('--ft', required=True)
    ap.add_argument('--panels-dir', default=paths.PANELS)
    ap.add_argument('--out')
    ap.add_argument('--n-boot', type=int, default=gate.N_BOOT)
    ap.add_argument('--seed', type=int, default=gate.SEED)
    args = ap.parse_args(argv)
    out = args.out or args.ft
    t0 = time.time()
    base, ft = read_runs(args.base, 'scores'), read_runs(args.ft, 'scores')
    panels = {p: load_panel(args.panels_dir, p) for p in PANELS if p in base and p in ft}
    result = gate.evaluate_gate(panels, base, ft, read_runs(args.base, 'swap.scores'),
                                read_runs(args.ft, 'swap.scores'), read_runs(args.base, 'spec_scores'),
                                read_runs(args.ft, 'spec_scores'), args.n_boot, args.seed)
    text = gate.to_text(result)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'gate1.json'), 'w') as f:
        json.dump(result, f, indent=2, default=float)
    with open(os.path.join(out, 'gate1.md'), 'w') as f:
        f.write(text)
    with open(os.path.join(out, 'gate1.manifest.json'), 'w') as f:
        json.dump({'base': os.path.abspath(args.base), 'ft': os.path.abspath(args.ft),
                   'panels_dir': os.path.abspath(args.panels_dir), 'panels': sorted(panels), 'n_boot': args.n_boot,
                   'seed': args.seed, 'pass': result['pass'], 'seconds': round(time.time() - t0, 1)}, f, indent=2)
    print(text)
    return 0 if result['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
