"""Write the ms-pred dataset directory (labels.tsv, splits/split.tsv, spec_files.hdf5, manifest.json) for GLACIER.

Usage: export_msp.py [--isoranker DIR] [--nist PATH] [--dest DIR] [--limit N] [--seed 0] [--tims-n 120000]
                     [--other-n 130000] [--per-group 2] [--neg-frac 0.3] [--val-n 10000] [--test-n 1000] [--min-peaks 3]
--limit N writes a ~N-row sample of the full selection (both strata, both modes, all splits) to <out>/msp-sample/
unless --dest is given. Needs rows.parquet, peaks/, structures.parquet, split.json, train_rows.npy, pool/pool.parquet
under --isoranker and external/nist14_rows.npy (export_nist.py).
"""
import argparse
import dataclasses
import importlib.util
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

from fmadapt import export
from fmadapt.constants import MSPRED_COMMIT
from isoranker.spectra import PeakStore
from isoranker.splits import load_split, sha256_file

DEFAULT_NIST = os.path.join(paths.OUT, 'external', 'nist14_rows.npy')
MSPRED_PYTHON = os.path.join(paths.MSPRED, '.venv', 'bin', 'python')


def h5_python():
    """Interpreter for the HDF5 writer: this one when it has h5py, else the ms-pred env."""
    return sys.executable if importlib.util.find_spec('h5py') else MSPRED_PYTHON


def _counts(series):
    return {str(k): int(v) for k, v in sorted(series.value_counts().items(), key=lambda kv: str(kv[0]))}


def build(isoranker_dir, nist, dest, params, limit=None):
    """Select rows, write the dataset files under dest and dest/manifest.json; return the manifest."""
    t0 = time.time()
    files = {'rows': os.path.join(isoranker_dir, 'rows.parquet'),
             'offsets': os.path.join(isoranker_dir, 'peaks', 'offsets.npy'),
             'structures': os.path.join(isoranker_dir, 'structures.parquet'),
             'split': os.path.join(isoranker_dir, 'split.json'),
             'train_rows': os.path.join(isoranker_dir, 'train_rows.npy'),
             'pool': os.path.join(isoranker_dir, 'pool', 'pool.parquet'), 'nist14_rows': nist}
    rows = pd.read_parquet(files['rows'], columns=export.ROW_COLUMNS)
    store = PeakStore(os.path.join(isoranker_dir, 'peaks'))
    struct = export.first_by_ikey(pd.read_parquet(files['structures'], columns=['ikey', 'smiles', 'formula']))
    pool = pd.read_parquet(files['pool'], columns=['ikey', 'coconut'])
    coconut = frozenset(pool.loc[pool['coconut'], 'ikey'].tolist())
    selected, report = export.select(rows, store.counts(), load_split(files['split']), np.load(files['train_rows']),
                                     np.load(nist), frozenset(struct.index), coconut, params)
    full_counts = _counts(selected['split'])
    if limit is not None:
        selected = export.subsample(selected, limit, params.seed)
    labels = export.labels_frame(selected, struct)
    split_df = export.split_frame(selected)
    os.makedirs(os.path.join(dest, 'splits'), exist_ok=True)
    out_files = {'labels.tsv': os.path.join(dest, 'labels.tsv'),
                 'splits/split.tsv': os.path.join(dest, 'splits', 'split.tsv'),
                 'spec_files.hdf5': os.path.join(dest, 'spec_files.hdf5')}
    labels.to_csv(out_files['labels.tsv'], sep='\t', index=False)
    split_df.to_csv(out_files['splits/split.tsv'], sep='\t', index=False)
    t1 = time.time()
    writer = h5_python()
    n_spec = export.write_spec_files(out_files['spec_files.hdf5'],
                                     export.spec_texts(labels, selected['ce'].to_numpy(), store), writer)
    by = labels.assign(split=split_df['split'].to_numpy(), mode=selected['mode'].to_numpy())
    manifest = {
        'mspred_commit': MSPRED_COMMIT, 'params': dataclasses.asdict(params), 'limit': limit,
        'h5_writer_python': os.path.relpath(writer, paths.REPO) if writer.startswith(paths.REPO) else writer,
        'inputs': {k: {'path': os.path.relpath(p, paths.REPO), 'sha256': sha256_file(p)} for k, p in files.items()},
        'selection': report, 'full_selection_by_split': full_counts,
        'counts': {'rows': len(labels), 'spec_files': n_spec, 'groups': int(labels['group'].nunique()),
                   'split': _counts(by['split']), 'stratum': _counts(by['stratum']),
                   'split_stratum': _counts(by['split'] + '/' + by['stratum']),
                   'ionization': _counts(by['ionization']), 'instrument': _counts(by['instrument']),
                   'mode': _counts(by['mode'].map({1: 'positive', 0: 'negative'})),
                   'dataset': _counts(by['dataset']),
                   'train_coconut': int(selected.loc[selected['split'] == 'train', 'coconut'].sum())},
        'sha256': {k: sha256_file(p) for k, p in out_files.items()},
        'seconds': {'total': round(time.time() - t0, 2), 'spec_files': round(time.time() - t1, 2)},
    }
    with open(os.path.join(dest, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--isoranker', default=paths.ISORANKER)
    ap.add_argument('--nist', default=DEFAULT_NIST)
    ap.add_argument('--dest', default=None, help='default: <out>/msp, or <out>/msp-sample with --limit')
    ap.add_argument('--limit', type=int, default=None)
    defaults = export.SelectParams()
    for field in dataclasses.fields(export.SelectParams):
        value = getattr(defaults, field.name)
        ap.add_argument('--' + field.name.replace('_', '-'), type=type(value), default=value)
    args = ap.parse_args(argv)
    params = export.SelectParams(**{f.name: getattr(args, f.name) for f in dataclasses.fields(export.SelectParams)})
    dest = args.dest or (os.path.join(paths.OUT, 'msp-sample') if args.limit else paths.MSP_DATASET)
    manifest = build(args.isoranker, args.nist, dest, params, args.limit)
    print(json.dumps({'dest': dest, 'counts': manifest['counts'], 'seconds': manifest['seconds']}, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
