"""Build <out>/split.json and <out>/train_rows.npy (structure holdouts and training rows), or --check their invariants.

Usage: build_splits.py [--out DIR] [--validation validation.json] [--check]
Writes <out>/split.json, <out>/train_rows.npy and <out>/split.manifest.json. --check re-derives the masks from disk and
exits 1 if any invariant is violated.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import paths
from isoranker import splits


def _inputs(out):
    return {'structures': os.path.join(out, 'structures.parquet'), 'rows': os.path.join(out, 'rows.parquet'),
            'offsets': os.path.join(out, 'peaks', 'offsets.npy')}


def _load(out):
    files = _inputs(out)
    structures = pd.read_parquet(files['structures'], columns=['inchikey14', 'ikey', 'group'])
    rows = pd.read_parquet(files['rows'], columns=splits.ROW_COLUMNS)
    return structures, rows, splits.peak_counts(out)


def _by_lib(rows, mask):
    counts = rows.loc[mask, 'ingest_lib'].value_counts()
    return {str(k): int(v) for k, v in sorted(counts.items())}


def build(out, validation):
    """Compute and write split.json, train_rows.npy and split.manifest.json; return the manifest."""
    t0 = time.time()
    structures, rows, n_peaks = _load(out)
    split = splits.compute_split(structures, rows, n_peaks, splits.load_holdout(validation))
    files = dict(_inputs(out), validation=validation)
    split['inputs'] = {name: {'path': os.path.relpath(p, paths.REPO), 'sha256': splits.sha256_file(p)}
                       for name, p in files.items()}
    split_path = os.path.join(out, 'split.json')
    with open(split_path, 'w') as f:
        json.dump(split, f, indent=1)
    loaded = splits.load_split(split_path)
    train = splits.training_mask(rows, loaded, n_peaks)
    train_path = os.path.join(out, 'train_rows.npy')
    np.save(train_path, np.flatnonzero(train).astype(np.int64))

    usable = splits.usable_mask(rows, n_peaks)
    group = rows['group'].to_numpy()
    usable_per_set = {}
    for key in ('H_B', 'H_A', 'VAL'):
        in_set = usable & np.isin(group, sorted(loaded[key]))
        usable_per_set[key] = {'rows': int(in_set.sum()), 'by_lib': _by_lib(rows, in_set)}
    manifest = {
        'inputs': split['inputs'],
        'counts': dict(split['counts'], rows=len(rows), usable_rows=int(usable.sum()),
                       usable_rows_by_lib=_by_lib(rows, usable), usable_rows_per_set=usable_per_set,
                       training_rows=int(train.sum()), training_rows_by_lib=_by_lib(rows, train)),
        'seconds': round(time.time() - t0, 2),
        'sha256': {'split.json': splits.sha256_file(split_path), 'train_rows.npy': splits.sha256_file(train_path)},
    }
    with open(os.path.join(out, 'split.manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def check(out):
    """Violated invariants of the split on disk (empty = pass)."""
    structures, rows, n_peaks = _load(out)
    split = splits.load_split(os.path.join(out, 'split.json'))
    train_rows = np.load(os.path.join(out, 'train_rows.npy'))
    pool_path = os.path.join(out, 'pool', 'pool.parquet')
    pool = pd.read_parquet(pool_path, columns=['ikey']) if os.path.exists(pool_path) else None
    return splits.check_invariants(rows, split, n_peaks, train_rows, structures, pool)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=paths.OUT)
    ap.add_argument('--validation', default=paths.VALIDATION_MANIFEST)
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args(argv)
    if args.check:
        errors = check(args.out)
        for e in errors:
            print(f'VIOLATION: {e}', file=sys.stderr)
        print('split check:', 'FAIL' if errors else 'ok')
        return 1 if errors else 0
    manifest = build(args.out, args.validation)
    print(json.dumps(manifest['counts'], indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
