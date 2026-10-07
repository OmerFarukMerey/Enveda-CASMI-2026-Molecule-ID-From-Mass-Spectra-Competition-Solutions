"""Write <out>/panels/: per-spectrum query tables and SMILES candidate tables of the isoranker panels for GLACIER scoring.

Usage: export_panels.py [--isoranker DIR] [--nist PATH] [--out DIR] [--panels np_b,holdout_b,xinst_a] [--seed 0]
Reads panels/<panel>.{queries,candidates}.parquet, rows.parquet, peaks/ and pool/pool.parquet under --isoranker and
external/nist14_rows.npy; np_b keeps every query, holdout_b and xinst_a a seeded 800-query subsample.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import paths
import pyarrow.parquet as pq

ISORANKER_PKG = os.path.join(os.path.dirname(paths.SOLUTION), 'isomer-ranker')
if ISORANKER_PKG not in sys.path:
    sys.path.insert(0, ISORANKER_PKG)

from fmadapt import export
from isoranker.spectra import PeakStore
from isoranker.splits import sha256_file

DEFAULT_NIST = os.path.join(paths.OUT, 'external', 'nist14_rows.npy')


def build(isoranker_dir, nist, out, names, seed=export.PANEL_SEED):
    """Export the requested panels and panels/manifest.json; return the manifest."""
    t0 = time.time()
    files = {'rows': os.path.join(isoranker_dir, 'rows.parquet'),
             'offsets': os.path.join(isoranker_dir, 'peaks', 'offsets.npy'),
             'pool': os.path.join(isoranker_dir, 'pool', 'pool.parquet'), 'nist14_rows': nist}
    for name in names:
        for kind in ('queries', 'candidates'):
            files[f'{name}.{kind}'] = os.path.join(isoranker_dir, 'panels', f'{name}.{kind}.parquet')
    rows = pd.read_parquet(files['rows'], columns=['row_index', 'mode', 'adduct', 'instr', 'ce', 'precursor_mz'])
    rows = rows.set_index('row_index')
    pool = pd.read_parquet(files['pool'], columns=['smiles', 'formula'])
    store = PeakStore(os.path.join(isoranker_dir, 'peaks'))
    nist_rows = np.load(nist)
    folder = os.path.join(out, 'panels')
    os.makedirs(folder, exist_ok=True)
    manifest = {'seed': seed, 'sizes': {n: export.PANEL_SIZES[n] for n in names},
                'inputs': {k: {'path': os.path.relpath(p, paths.REPO), 'sha256': sha256_file(p)}
                           for k, p in files.items()}, 'panels': {}}
    for name in names:
        t1 = time.time()
        q, c, report = export.panel_frames(pd.read_parquet(files[f'{name}.queries']),
                                           pd.read_parquet(files[f'{name}.candidates']), rows, store, pool,
                                           nist_rows, export.PANEL_SIZES[name], seed)
        written = {f'{name}.queries.parquet': q, f'{name}.candidates.parquet': c}
        for fname, table in written.items():
            pq.write_table(table, os.path.join(folder, fname), compression='zstd')
        qdf = q.select(['mode', 'msp_adduct', 'instrument']).to_pandas()
        report.update({
            'by_mode': {str(k): int(v) for k, v in qdf['mode'].value_counts().sort_index().items()},
            'by_msp_adduct': {str(k): int(v) for k, v in qdf['msp_adduct'].value_counts(dropna=False).items()},
            'by_instrument': {str(k): int(v) for k, v in qdf['instrument'].value_counts().items()},
            'seconds': round(time.time() - t1, 2),
            'sha256': {f: sha256_file(os.path.join(folder, f)) for f in written},
        })
        manifest['panels'][name] = report
    manifest['seconds'] = round(time.time() - t0, 2)
    with open(os.path.join(folder, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--isoranker', default=paths.ISORANKER)
    ap.add_argument('--nist', default=DEFAULT_NIST)
    ap.add_argument('--out', default=paths.OUT)
    ap.add_argument('--panels', default=','.join(export.PANEL_SIZES))
    ap.add_argument('--seed', type=int, default=export.PANEL_SEED)
    args = ap.parse_args(argv)
    names = [n for n in args.panels.split(',') if n]
    unknown = sorted(set(names) - set(export.PANEL_SIZES))
    if unknown:
        ap.error(f'unknown panels: {unknown}')
    manifest = build(args.isoranker, args.nist, args.out, names, args.seed)
    print(json.dumps({k: {x: v[x] for x in ('source_queries', 'queries', 'spectra', 'candidates',
                                            'nist14_spectra_dropped', 'nist14_queries_dropped', 'msp_adduct_null')}
                      for k, v in manifest['panels'].items()}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
