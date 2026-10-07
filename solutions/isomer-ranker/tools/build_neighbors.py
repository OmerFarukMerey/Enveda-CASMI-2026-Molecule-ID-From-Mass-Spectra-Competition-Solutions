"""Build <out>/pool/neighbors.npy: per negative-eligible pool row, its most Morgan-similar same-formula eligible rows.

Usage: build_neighbors.py [--out DIR] [--m 32]
Eligible = splits.negative_mask and ikey a training positive (the TrainData neg_source='positives' rule). Row r of the
int32 (n_pool, M) table lists the M other eligible rows with r's formula ordered by Tanimoto on the Morgan r2 bits
(fp bits [0, 2048)) descending, ties by row index ascending, padded with -1; non-eligible rows are all -1. Writes
pool/neighbors.manifest.json (inputs, counts, similarity summary, seconds, sha256). Deterministic.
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
from isoranker.constants import FP_MORGAN_BITS

DEFAULT_M = 32
REPORT_RANKS = (1, 8, 32)


def eligible_rows(out, pool):
    """bool mask over pool rows: negative-eligible and a training-positive ikey."""
    split = splits.load_split(os.path.join(out, 'split.json'))
    positives = panels.training_positive_ikeys(out)
    ikeys = pool['ikey'].to_numpy(dtype=object)
    return splits.negative_mask(pool, split) & np.fromiter((k in positives for k in ikeys), dtype=bool,
                                                          count=len(ikeys))


def neighbor_table(formulas, fp, eligible, m):
    """(int32 (n, m) neighbor rows, float32 (n, m) similarities, NaN where padded) per the module rule."""
    n = len(formulas)
    table = np.full((n, m), -1, dtype=np.int32)
    sims = np.full((n, m), np.nan, dtype=np.float32)
    if len(formulas) > 1 and not (formulas[:-1] <= formulas[1:]).all():
        raise ValueError('pool.parquet must be sorted by formula')
    _, starts = np.unique(formulas, return_index=True)
    ends = np.append(starts[1:], n)
    morgan_bytes = FP_MORGAN_BITS // 8
    for s, e in zip(starts.tolist(), ends.tolist()):
        idx = s + np.flatnonzero(eligible[s:e])
        g = len(idx)
        if g < 2:
            continue
        bits = np.unpackbits(np.asarray(fp[idx, :morgan_bytes]), axis=1).astype(np.float32)
        inter = bits @ bits.T
        count = bits.sum(axis=1)
        union = count[:, None] + count[None, :] - inter
        sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        np.fill_diagonal(sim, -np.inf)
        k = min(m, g - 1)
        order = np.argsort(-sim, axis=1, kind='stable')[:, :k]  # columns are in row order: ties -> lower row first
        table[idx, :k] = idx[order]
        sims[idx, :k] = np.take_along_axis(sim, order, axis=1)
    return table, sims


def _summary(values):
    v = values[~np.isnan(values)]
    return {'rows': len(v), 'mean': round(float(v.mean()), 4) if len(v) else None,
            'p50': round(float(np.percentile(v, 50)), 4) if len(v) else None}


def build(out, m=DEFAULT_M):
    """Write pool/neighbors.npy and pool/neighbors.manifest.json; return the manifest."""
    t0 = time.time()
    files = {'pool': os.path.join(out, 'pool', 'pool.parquet'), 'fp': os.path.join(out, 'pool', 'fp.npy'),
             'split': os.path.join(out, 'split.json'), 'rows': os.path.join(out, 'rows.parquet'),
             'train_rows': os.path.join(out, 'train_rows.npy')}
    pool = pd.read_parquet(files['pool'], columns=['ikey', 'formula'])
    fp = np.load(files['fp'], mmap_mode='r')
    if len(fp) != len(pool):
        raise ValueError(f'fp.npy has {len(fp)} rows, pool.parquet {len(pool)}')
    eligible = eligible_rows(out, pool)
    formulas = pool['formula'].to_numpy(dtype=object)
    table, sims = neighbor_table(formulas, fp, eligible, m)
    path = os.path.join(out, 'pool', 'neighbors.npy')
    np.save(path, table)
    n_nb = (table >= 0).sum(axis=1)[eligible]
    manifest = {
        'inputs': {k: {'path': os.path.relpath(p, paths.REPO), 'sha256': splits.sha256_file(p)}
                   for k, p in files.items()},
        'm': m,
        'eligible_rows': int(eligible.sum()),
        'groups': len(np.unique(formulas[eligible])),
        'rows_with_neighbor': int((n_nb >= 1).sum()),
        'mean_neighbors': round(float(n_nb.mean()), 3) if len(n_nb) else None,
        'similarity': {f'rank_{r}': _summary(sims[:, r - 1]) for r in REPORT_RANKS if r <= m},
        'seconds': round(time.time() - t0, 1),
        'sha256': {'neighbors.npy': splits.sha256_file(path)},
    }
    with open(os.path.join(out, 'pool', 'neighbors.manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=paths.OUT)
    ap.add_argument('--m', type=int, default=DEFAULT_M)
    args = ap.parse_args(argv)
    if args.m < 1:
        raise SystemExit('--m must be >= 1')
    manifest = build(args.out, args.m)
    print(json.dumps({k: v for k, v in manifest.items() if k != 'inputs'}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
