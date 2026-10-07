"""Build data/isoranker/pool/: the train ∪ COCONUT candidate pool deduplicated by metric ikey, plus packed fingerprints.

Usage: build_pool.py [--source POOL.parquet] [--out DIR] [--workers N] [--limit N]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import paths
import pyarrow as pa
import pyarrow.parquet as pq
from isoranker import identity, molfeat
from isoranker.constants import FP_BYTES

SOURCE_COLUMNS = ['smiles', 'canonical14', 'in_train', 'coconut']


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def build_pool(source, workers=None, limit=None):
    """(pool DataFrame, packed fingerprints, counts dict) from a source pool parquet."""
    src = pq.read_table(source, columns=SOURCE_COLUMNS).to_pandas()
    if limit is not None:
        src = src.iloc[:limit]
    n_source = len(src)
    src = src.reset_index(drop=True)
    src['src_row'] = np.arange(n_source, dtype=np.int64)
    described = identity.describe_many(src['smiles'].tolist(), workers=workers)
    src['ikey'] = [d[0] for d in described]
    src['formula'] = [d[1] for d in described]
    src['exact_mass'] = np.array([np.nan if d[2] is None else d[2] for d in described], dtype=np.float64)
    good = src['ikey'].notna() & src['formula'].notna()
    bad_rows = int((~good).sum())
    src = src[good]
    src['in_train'] = src['in_train'].astype(bool)
    src['coconut'] = src['coconut'].astype(bool)

    flags = src.groupby('ikey', sort=False)[['in_train', 'coconut']].any()
    rep = (src.sort_values(['in_train', 'src_row'], ascending=[False, True], kind='mergesort')
           .drop_duplicates('ikey', keep='first'))
    duplicates_merged = len(src) - len(rep)
    rep = rep.drop(columns=['in_train', 'coconut']).join(flags, on='ikey')
    rep = rep.sort_values(['formula', 'ikey'], kind='mergesort').reset_index(drop=True)

    fp, valid = molfeat.fingerprints_many(rep['smiles'].tolist(), workers=workers)
    fp_failures = int((~valid).sum())
    rep, fp = rep[valid].reset_index(drop=True), np.ascontiguousarray(fp[valid])

    stereo_key_changes = int((rep['canonical14'].astype(object) != rep['ikey']).sum())
    pool = rep[['ikey', 'smiles', 'formula', 'exact_mass', 'in_train', 'coconut', 'src_row']]
    counts = {
        'source_rows': n_source,
        'bad_rows': bad_rows,
        'fingerprint_failures': fp_failures,
        'duplicates_merged': int(duplicates_merged),
        'kept': len(pool),
        'in_train_kept': int(pool['in_train'].sum()),
        'coconut_kept': int(pool['coconut'].sum()),
        'distinct_formulas': int(pool['formula'].nunique()),
        'stereo_key_changes': stereo_key_changes,
    }
    return pool, fp, counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--source', default=paths.POOL_SOURCE)
    ap.add_argument('--out', default=paths.OUT)
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--limit', type=int, default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    pool, fp, counts = build_pool(args.source, workers=args.workers, limit=args.limit)
    assert fp.shape == (len(pool), FP_BYTES)
    out_dir = os.path.join(args.out, 'pool')
    os.makedirs(out_dir, exist_ok=True)
    pool_path, fp_path = os.path.join(out_dir, 'pool.parquet'), os.path.join(out_dir, 'fp.npy')
    schema = pa.schema([('ikey', pa.string()), ('smiles', pa.string()), ('formula', pa.string()),
                        ('exact_mass', pa.float64()), ('in_train', pa.bool_()), ('coconut', pa.bool_()),
                        ('src_row', pa.int64())])
    table = pa.Table.from_pandas(pool, schema=schema, preserve_index=False).replace_schema_metadata(None)
    pq.write_table(table, pool_path, compression='zstd')
    np.save(fp_path, fp)

    manifest = {
        'inputs': {'source': {'path': os.path.abspath(args.source), 'bytes': os.path.getsize(args.source)}},
        'parameters': {'limit': args.limit, 'workers': args.workers},
        'counts': counts,
        'seconds': round(time.time() - t0, 1),
        'outputs': {'pool.parquet': _sha256(pool_path), 'fp.npy': _sha256(fp_path)},
    }
    with open(os.path.join(out_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"pool: kept {counts['kept']} of {counts['source_rows']} source rows "
          f"(bad {counts['bad_rows']}, fp failures {counts['fingerprint_failures']}) -> {out_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
