"""Build structures.parquet and rows.parquet: metric keys, union-find groups and per-row cleaning flags from train.parquet.

Usage: build_structures.py [--train PATH] [--out DIR] [--workers N] [--limit-row-groups K]
Writes <out>/structures.parquet, <out>/rows.parquet and <out>/structures.manifest.json.
"""
import argparse
import collections
import hashlib
import json
import os
import time

import numpy as np
import paths
import pyarrow as pa
import pyarrow.parquet as pq
from isoranker import identity
from isoranker.constants import ADDUCT_INDEX
from isoranker.rowinfo import (
    dense_groups,
    drop_reason,
    instrument_family,
    mean_ce,
    spectrum_digest,
)

COLUMNS = [
    'inchikey14', 'normalized_smiles', 'ingest_lib', 'adduct', 'ionization_mode', 'instrument_type',
    'collision_energy_ev', 'precursor_mz', 'precursor_error_ppm', 'ms2_mzs', 'ms2_normalized_intensities',
]

STRUCTURES_SCHEMA = pa.schema([
    ('inchikey14', pa.string()), ('smiles', pa.string()), ('ikey', pa.string()), ('group', pa.int32()),
    ('formula', pa.string()), ('exact_mass', pa.float64()), ('n_rows', pa.int32()), ('libs', pa.string()),
])

ROWS_SCHEMA = pa.schema([
    ('row_index', pa.int64()), ('group', pa.int32()), ('ikey', pa.string()), ('ingest_lib', pa.string()),
    ('adduct', pa.string()), ('adduct_idx', pa.int8()), ('mode', pa.int8()), ('instr', pa.int8()),
    ('ce', pa.float32()), ('ce_n', pa.int8()), ('precursor_mz', pa.float64()), ('precursor_error_ppm', pa.float32()),
    ('drop_reason', pa.string()), ('keep', pa.bool_()),
])


def _list_slices(column):
    """(offsets, float64 values) of a list<float> column; null lists come out empty."""
    arr = column.combine_chunks()
    offsets = arr.offsets.to_numpy()
    values = arr.values.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    return offsets, values


def _code(table, value):
    """Index of value in an insertion-ordered code table."""
    code = table.get(value)
    if code is None:
        code = table[value] = len(table)
    return code


def scan(train, limit_row_groups=None):
    """One streamed pass: per-row compact columns plus per-inchikey14 first SMILES, row count and libraries."""
    pf = pq.ParquetFile(train)
    n_groups = pf.num_row_groups if limit_row_groups is None else min(limit_row_groups, pf.num_row_groups)
    keys, libs, adducts = {}, {}, {}
    first_smiles, n_rows, key_libs = [], [], []
    acc = collections.defaultdict(list)
    for g in range(n_groups):
        t = pf.read_row_group(g, columns=COLUMNS)
        mz_off, mz_val = _list_slices(t.column('ms2_mzs'))
        it_off, it_val = _list_slices(t.column('ms2_normalized_intensities'))
        cols = {c: t.column(c).to_pylist() for c in COLUMNS if c not in ('ms2_mzs', 'ms2_normalized_intensities')}
        for i in range(t.num_rows):
            key = cols['inchikey14'][i]
            k = keys.get(key)
            if k is None:
                k = keys[key] = len(keys)
                first_smiles.append(cols['normalized_smiles'][i])
                n_rows.append(0)
                key_libs.append(set())
            lib = cols['ingest_lib'][i]
            n_rows[k] += 1
            key_libs[k].add(lib)
            ce, ce_n = mean_ce(cols['collision_energy_ev'][i])
            ppm = cols['precursor_error_ppm'][i]
            acc['key'].append(k)
            acc['lib'].append(_code(libs, lib))
            acc['adduct'].append(_code(adducts, cols['adduct'][i]))
            acc['mode'].append(1 if cols['ionization_mode'][i] == 'positive' else 0)
            acc['instr'].append(instrument_family(cols['instrument_type'][i], lib))
            acc['ce'].append(ce)
            acc['ce_n'].append(ce_n)
            acc['precursor_mz'].append(cols['precursor_mz'][i])
            acc['ppm'].append(np.nan if ppm is None else ppm)
            acc['digest'].append(spectrum_digest(mz_val[mz_off[i]:mz_off[i + 1]], it_val[it_off[i]:it_off[i + 1]]))
        print(f'row group {g + 1}/{n_groups}: {len(acc["key"])} rows, {len(keys)} structures', flush=True)
    return {
        'keys': list(keys), 'libs': list(libs), 'adducts': list(adducts), 'first_smiles': first_smiles,
        'n_rows': n_rows, 'key_libs': key_libs, 'rows': acc, 'row_groups': n_groups,
    }


def _write(table, path):
    pq.write_table(table, path, compression='zstd')
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def build(train, out, workers=None, limit_row_groups=None):
    """Run the scan, describe the structures, assign groups and drop reasons, write outputs; return the manifest."""
    t0 = time.time()
    s = scan(train, limit_row_groups)
    keys, rows = s['keys'], s['rows']
    described = identity.describe_many(s['first_smiles'], workers=workers)
    key_ikey = [d[0] for d in described]
    node_group = dense_groups(zip(keys, key_ikey))
    key_group = np.array([node_group[k] for k in keys], dtype=np.int32)

    row_key = np.asarray(rows['key'], dtype=np.int64)
    row_group = key_group[row_key]
    reasons = [
        drop_reason(key_ikey[k], s['adducts'][a], p)
        for k, a, p in zip(rows['key'], rows['adduct'], rows['ppm'])
    ]
    digest_groups = collections.defaultdict(set)
    for d, g in zip(rows['digest'], row_group.tolist()):
        digest_groups[d].add(g)
    conflict = {d for d, gs in digest_groups.items() if len(gs) > 1}
    conflict_rows = 0
    for i, d in enumerate(rows['digest']):
        if d in conflict:
            conflict_rows += 1
            if reasons[i] == '':
                reasons[i] = 'conflict_dup'
    del digest_groups

    n = len(row_key)
    lib_names = np.array(s['libs'], dtype=object)[np.asarray(rows['lib'], dtype=np.int64)] if n else []
    adduct_names = np.array(s['adducts'], dtype=object)[np.asarray(rows['adduct'], dtype=np.int64)] if n else []
    adduct_idx = np.array([ADDUCT_INDEX.get(a, -1) for a in s['adducts']], dtype=np.int8)
    keep = np.array([r == '' for r in reasons], dtype=bool)
    rows_table = pa.Table.from_arrays([
        pa.array(np.arange(n, dtype=np.int64)),
        pa.array(row_group, type=pa.int32()),
        pa.array([key_ikey[k] for k in rows['key']], type=pa.string()),
        pa.array(list(lib_names), type=pa.string()),
        pa.array(list(adduct_names), type=pa.string()),
        pa.array(adduct_idx[np.asarray(rows['adduct'], dtype=np.int64)], type=pa.int8()),
        pa.array(np.asarray(rows['mode'], dtype=np.int8)),
        pa.array(np.asarray(rows['instr'], dtype=np.int8)),
        pa.array(np.asarray(rows['ce'], dtype=np.float32)),
        pa.array(np.asarray(rows['ce_n'], dtype=np.int8)),
        pa.array(np.asarray(rows['precursor_mz'], dtype=np.float64)),
        pa.array(np.asarray(rows['ppm'], dtype=np.float32)),
        pa.array(reasons, type=pa.string()),
        pa.array(keep),
    ], schema=ROWS_SCHEMA)

    order = sorted(range(len(keys)), key=keys.__getitem__)
    structures_table = pa.Table.from_arrays([
        pa.array([keys[k] for k in order], type=pa.string()),
        pa.array([s['first_smiles'][k] for k in order], type=pa.string()),
        pa.array([key_ikey[k] for k in order], type=pa.string()),
        pa.array(key_group[order] if order else np.zeros(0, np.int32), type=pa.int32()),
        pa.array([described[k][1] for k in order], type=pa.string()),
        pa.array([described[k][2] for k in order], type=pa.float64()),
        pa.array([s['n_rows'][k] for k in order], type=pa.int32()),
        pa.array([','.join(sorted(s['key_libs'][k])) for k in order], type=pa.string()),
    ], schema=STRUCTURES_SCHEMA)

    os.makedirs(out, exist_ok=True)
    sha = {
        'structures.parquet': _write(structures_table, os.path.join(out, 'structures.parquet')),
        'rows.parquet': _write(rows_table, os.path.join(out, 'rows.parquet')),
    }
    kept_per_lib = collections.Counter(lib for lib, k in zip(lib_names, keep) if k)
    manifest = {
        'inputs': {'train': {'path': os.path.abspath(train), 'bytes': os.path.getsize(train)}},
        'parameters': {'limit_row_groups': limit_row_groups, 'row_groups_read': s['row_groups']},
        'counts': {
            'rows': n,
            'structures': len(keys),
            'groups': int(key_group.max()) + 1 if len(keys) else 0,
            'bad_smiles_structures': sum(k is None for k in key_ikey),
            'drop_reason': dict(sorted(collections.Counter(reasons).items())),
            'conflict_digests': len(conflict),
            'conflict_rows': conflict_rows,
            'kept_rows_per_lib': dict(sorted(kept_per_lib.items())),
        },
        'seconds': round(time.time() - t0, 1),
        'sha256': sha,
    }
    with open(os.path.join(out, 'structures.manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--train', default=paths.TRAIN)
    ap.add_argument('--out', default=paths.OUT)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--limit-row-groups', type=int, default=None)
    args = ap.parse_args(argv)
    m = build(args.train, args.out, workers=args.workers, limit_row_groups=args.limit_row_groups)
    print(json.dumps(m['counts']), f"{m['seconds']}s", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
