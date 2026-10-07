"""Build <out>/panels/: the np_b, holdout_b, xinst_a and val isomer panels and their manifest.json.

Usage: build_panels.py [--out DIR] [--validation validation.json] [--panels np_b,holdout_b,xinst_a,val]
Needs split.json, train_rows.npy, rows.parquet, structures.parquet, peaks/offsets.npy and pool/pool.parquet under --out.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import paths
from isoranker import panels, splits


def build(out, validation, names=panels.PANELS):
    """Write the requested panels and panels/manifest.json; return the manifest."""
    t0 = time.time()
    files = {'split': os.path.join(out, 'split.json'), 'train_rows': os.path.join(out, 'train_rows.npy'),
             'rows': os.path.join(out, 'rows.parquet'),
             'structures': os.path.join(out, 'structures.parquet'),
             'offsets': os.path.join(out, 'peaks', 'offsets.npy'),
             'pool': os.path.join(out, 'pool', 'pool.parquet'), 'validation': validation}
    split = splits.load_split(files['split'])
    rows = pd.read_parquet(files['rows'], columns=panels.ROW_COLUMNS)
    structures = pd.read_parquet(files['structures'], columns=['inchikey14', 'ikey', 'group'])
    pool = panels.Pool(pd.read_parquet(files['pool'], columns=['ikey', 'formula', 'in_train']))
    train_pos = panels.training_positive_ikeys(out)
    holdout = splits.load_holdout(validation)
    n_peaks = splits.peak_counts(out)
    manifest = {'inputs': {k: {'path': os.path.relpath(p, paths.REPO), 'sha256': splits.sha256_file(p)}
                           for k, p in files.items()}, 'panels': {}}
    for name in names:
        t1 = time.time()
        q, c, skips = panels.build_panel(name, rows, n_peaks, split, pool, structures, train_pos, holdout)
        written = panels.write_panel(out, name, q, c)
        n = q['n_candidates'].to_numpy(dtype=np.float64)
        manifest['panels'][name] = {
            'queries': len(q), 'candidates': len(c), 'skips': dict(sorted(skips.items())),
            'n_candidates': {'mean': round(float(n.mean()), 3) if len(n) else None,
                             'p50': float(np.percentile(n, 50)) if len(n) else None,
                             'p90': float(np.percentile(n, 90)) if len(n) else None},
            'seconds': round(time.time() - t1, 2),
            'sha256': {os.path.basename(p): splits.sha256_file(p) for p in written},
        }
    manifest['seconds'] = round(time.time() - t0, 2)
    with open(os.path.join(out, 'panels', 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=paths.OUT)
    ap.add_argument('--validation', default=paths.VALIDATION_MANIFEST)
    ap.add_argument('--panels', default=','.join(panels.PANELS))
    args = ap.parse_args(argv)
    names = [n for n in args.panels.split(',') if n]
    unknown = sorted(set(names) - set(panels.PANELS))
    if unknown:
        ap.error(f'unknown panels: {unknown}')
    manifest = build(args.out, args.validation, names)
    print(json.dumps({k: {'queries': v['queries'], 'skips': v['skips']} for k, v in manifest['panels'].items()},
                     indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
