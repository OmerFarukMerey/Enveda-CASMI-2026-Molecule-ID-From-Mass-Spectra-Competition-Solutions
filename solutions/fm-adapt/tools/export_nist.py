"""Write external/nist14_rows.npy: train row_index values matching GNPS-NIST14-MATCHES, plus its manifest.

Usage: export_nist.py [--isoranker DIR] [--mgf PATH] [--out DIR]
Reads rows.parquet and peaks/ under --isoranker; writes <out>/external/nist14_rows.npy and nist14_rows.manifest.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import paths

ISORANKER_PKG = os.path.join(os.path.dirname(paths.SOLUTION), 'isomer-ranker')
if ISORANKER_PKG not in sys.path:
    sys.path.insert(0, ISORANKER_PKG)

from fmadapt import nistmatch
from isoranker.spectra import PeakStore
from isoranker.splits import sha256_file


def build(isoranker_dir, mgf, out):
    """Match every row of rows.parquet against the MGF library; write the row array and manifest; return manifest."""
    t0 = time.time()
    files = {'mgf': mgf, 'rows': os.path.join(isoranker_dir, 'rows.parquet'),
             'offsets': os.path.join(isoranker_dir, 'peaks', 'offsets.npy')}
    with open(mgf) as f:
        library = nistmatch.parse_mgf(f)
    index = nistmatch.LibraryIndex(library)
    rows = pd.read_parquet(files['rows'], columns=['row_index', 'mode', 'precursor_mz', 'ingest_lib'])
    store = PeakStore(os.path.join(isoranker_dir, 'peaks'))
    hits = nistmatch.match_rows(index, rows['row_index'].to_numpy(), rows['mode'].to_numpy(),
                                rows['precursor_mz'].to_numpy(), store)
    folder = os.path.join(out, 'external')
    os.makedirs(folder, exist_ok=True)
    npy = os.path.join(folder, 'nist14_rows.npy')
    np.save(npy, hits)
    libs = rows.set_index('row_index').loc[hits, 'ingest_lib'].value_counts()
    manifest = {
        'inputs': {k: {'path': os.path.relpath(p, paths.REPO), 'sha256': sha256_file(p)} for k, p in files.items()},
        'params': {'precursor_tol_da': nistmatch.PRECURSOR_TOL_DA, 'peak_tol_da': nistmatch.PEAK_TOL_DA,
                   'top_peaks': nistmatch.TOP_PEAKS},
        'library': {'spectra': len(library), 'indexed': index.size, 'skipped': index.skipped},
        'rows_scanned': len(rows), 'rows_matched': int(hits.size),
        'by_ingest_lib': {k: int(v) for k, v in sorted(libs.items(), key=lambda kv: (-kv[1], kv[0]))},
        'sha256': {'nist14_rows.npy': sha256_file(npy)}, 'seconds': round(time.time() - t0, 2),
    }
    with open(os.path.join(folder, 'nist14_rows.manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--isoranker', default=paths.ISORANKER)
    ap.add_argument('--mgf', default=paths.NIST14_MGF)
    ap.add_argument('--out', default=paths.OUT)
    args = ap.parse_args(argv)
    manifest = build(args.isoranker, args.mgf, args.out)
    print(json.dumps({k: manifest[k] for k in ('library', 'rows_matched', 'by_ingest_lib', 'seconds')}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
