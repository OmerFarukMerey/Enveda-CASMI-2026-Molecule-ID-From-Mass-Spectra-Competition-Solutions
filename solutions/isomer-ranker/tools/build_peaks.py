"""Build the CSR peak store <out>/peaks/ (offsets.npy, mz.npy, it.npy) from train.parquet with spectra.preprocess.

Usage: build_peaks.py [--train PATH] [--out DIR] [--workers N] [--limit-row-groups K]
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import paths
import pyarrow.parquet as pq
from isoranker import constants
from isoranker.spectra import preprocess, write_store

COLUMNS = ['ms2_mzs', 'ms2_normalized_intensities', 'precursor_mz']
BATCH_ROWS = 8192


def _list_parts(arr):
    """(values float64, offsets int64, valid bool) of a list<double> array, nulls read as empty lists."""
    values = arr.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    offsets = arr.offsets.to_numpy().astype(np.int64)
    valid = ~arr.is_null().to_numpy(zero_copy_only=False)
    return values, offsets, valid


def process_row_group(args):
    """Worker: preprocess every row of one row group; returns (mz concat float32, it concat float16, lengths int64).

    The row group is decoded in batches of BATCH_ROWS through a buffered stream, so a worker never holds the whole
    decoded or compressed group.
    """
    train, group = args
    mzs, its, lengths = [], [], []
    reader = pq.ParquetFile(train, buffer_size=1 << 20, pre_buffer=False)
    for batch in reader.iter_batches(batch_size=BATCH_ROWS, row_groups=[group], columns=COLUMNS):
        mz_v, mz_o, mz_ok = _list_parts(batch.column('ms2_mzs'))
        it_v, it_o, it_ok = _list_parts(batch.column('ms2_normalized_intensities'))
        prec = batch.column('precursor_mz').to_numpy(zero_copy_only=False).astype(np.float64)
        n = np.zeros(batch.num_rows, dtype=np.int64)
        for r in range(batch.num_rows):
            if not (mz_ok[r] and it_ok[r]):
                continue
            mz, it = preprocess(mz_v[mz_o[r]:mz_o[r + 1]], it_v[it_o[r]:it_o[r + 1]], prec[r])
            n[r] = mz.size
            mzs.append(mz)
            its.append(it)
        lengths.append(n)
    mz = np.concatenate(mzs) if mzs else np.empty(0, dtype=np.float32)
    it = np.concatenate(its) if its else np.empty(0, dtype=np.float16)
    return mz, it, np.concatenate(lengths) if lengths else np.empty(0, dtype=np.int64)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--train', default=paths.TRAIN)
    ap.add_argument('--out', default=paths.OUT)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--limit-row-groups', type=int, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    n_groups = pq.ParquetFile(args.train).metadata.num_row_groups
    if args.limit_row_groups is not None:
        n_groups = min(n_groups, args.limit_row_groups)
    directory = os.path.join(args.out, 'peaks')
    tasks = [(args.train, g) for g in range(n_groups)]
    workers = max(1, min(args.workers, n_groups))

    def chunks(results):
        for g, chunk in enumerate(results):
            print(f'row group {g + 1}/{n_groups}: {chunk[2].size} rows', file=sys.stderr, flush=True)
            yield chunk

    with mp.get_context('spawn').Pool(workers) as pool:
        total = write_store(directory, chunks(pool.imap(process_row_group, tasks)))

    counts = np.diff(np.load(os.path.join(directory, 'offsets.npy')))
    outputs = {name: _sha256(os.path.join(directory, name)) for name in ('offsets.npy', 'mz.npy', 'it.npy')}
    manifest = {
        'inputs': {'train': {'path': os.path.abspath(args.train), 'size': os.path.getsize(args.train)}},
        'parameters': {
            'row_groups': n_groups,
            'PEAK_ABOVE_PRECURSOR_DA': constants.PEAK_ABOVE_PRECURSOR_DA,
            'PEAK_REL_FLOOR': constants.PEAK_REL_FLOOR,
            'MAX_PEAKS': constants.MAX_PEAKS,
            'MIN_PEAKS': constants.MIN_PEAKS,
        },
        'counts': {
            'rows': int(counts.size),
            'peaks': total,
            'rows_0_peaks': int((counts == 0).sum()),
            'rows_lt_min_peaks': int((counts < constants.MIN_PEAKS).sum()),
            'peaks_per_row_mean': float(counts.mean()) if counts.size else 0.0,
            'peaks_per_row_p50': float(np.percentile(counts, 50)) if counts.size else 0.0,
            'peaks_per_row_p95': float(np.percentile(counts, 95)) if counts.size else 0.0,
        },
        'seconds': round(time.time() - t0, 1),
        'outputs': outputs,
    }
    with open(os.path.join(directory, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
        f.write('\n')
    print(f'{counts.size} rows, {total} peaks -> {directory}', file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
