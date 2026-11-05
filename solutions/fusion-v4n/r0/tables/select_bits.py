"""Engine-2 fingerprint bit list (`fp_bits.npy`): raw bits whose frequency over the unique training structures is in [0.005, 0.995].

Rule (reproduces prvsiyan's public 6,930-bit list exactly, sha256 a61e372f...3013, on train.parquet as of 2026-09-15):
1. train.parquet rows with both `inchikey14` and `normalized_smiles`; one structure per `inchikey14` (first row in file
   order), keys sorted;
2. raw 10,407-bit fingerprint of each (common.raw_fingerprint: Morgan r2 4096 | Morgan r3 4096 | RDKit path 2048 maxPath 6
   | MACCS 167); unparsable SMILES are dropped;
3. keep bit b when 0.005 <= mean_b <= 0.995 (all structures, no sampling); indices ascending, int64.
The same rule is `casmi.structs.select_bits` (ahmedberatozer/casmi26-v4b-models, lo=0.005, hi=0.995) without its
200,000-row sample; the public list was derived this way (the legacy builder in github.com/cubres/enveda-casmi-2026).

usage: python solutions/fusion-v4n/r0/tables/select_bits.py [--train PATH] [--out DIR] [--workers N] [--expect 6930]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

LO, HI = 0.005, 0.995


def _counts_chunk(smis):
    """(bit counts over the parsable SMILES of the chunk, number parsed)."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    cnt = np.zeros(C.RAW_BITS, np.int64)
    n = 0
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        try:
            v = C.raw_fingerprint(m)
        except Exception:
            continue
        cnt += v
        n += 1
    return [(cnt, n)]


def train_structures(train: str):
    """(sorted unique inchikey14, their first normalized_smiles)."""
    import pyarrow.parquet as pq
    t = pq.read_table(train, columns=['inchikey14', 'normalized_smiles']).to_pandas().dropna()
    t = t.drop_duplicates('inchikey14').sort_values('inchikey14', kind='mergesort')
    return t.inchikey14.tolist(), t.normalized_smiles.tolist()


def select(smiles, workers: int, lo: float = LO, hi: float = HI):
    """(kept bit indices int64, counts int64[RAW_BITS], n structures fingerprinted)."""
    parts = C.parallel_map(_counts_chunk, smiles, workers, chunk=5000)
    cnt = np.sum([c for c, _ in parts], axis=0) if parts else np.zeros(C.RAW_BITS, np.int64)
    n = int(sum(k for _, k in parts))
    freq = cnt / max(n, 1)
    return np.where((freq >= lo) & (freq <= hi))[0].astype(np.int64), cnt, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', default=C.train_parquet())
    ap.add_argument('--out', default=C.out_dir('coco'))
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    ap.add_argument('--expect', type=int, default=C.ENGINE_NBITS, help='fail unless this many bits are kept (0: no check)')
    a = ap.parse_args()
    t0 = time.time()
    C.check_rdkit()
    keys, smiles = train_structures(a.train)
    bits, cnt, n = select(smiles, a.workers)
    if a.expect and len(bits) != a.expect:
        raise SystemExit(f'{len(bits)} bits kept, {a.expect} expected (engine-2 slices {C.ENGINE_NBITS} columns)')
    os.makedirs(a.out, exist_ok=True)
    out = os.path.join(a.out, 'fp_bits.npy')
    np.save(out, bits)
    lo_n, hi_n = LO * n, HI * n
    margin = {'structures': n, 'lo_count': lo_n, 'hi_count': hi_n,
              'min_kept_count': int(cnt[bits].min()), 'max_dropped_count_below_lo': int(cnt[cnt < lo_n].max()),
              'max_kept_count': int(cnt[bits].max()),
              'dropped_above_hi': int((cnt > hi_n).sum())}
    blocks, o = {}, 0
    for name, w in C.RAW_BLOCKS:
        blocks[name] = int(((bits >= o) & (bits < o + w)).sum()); o += w
    C.write_build(a.out, {'train': a.train}, [out],
                  {'train_structures': len(keys), 'fingerprinted': n, 'bits': int(len(bits)), 'bits_per_block': blocks},
                  {'structures': 'train.parquet, first normalized_smiles per inchikey14, keys sorted',
                   'raw': 'Morgan r2 4096 | Morgan r3 4096 | RDKitFP 2048 maxPath 6 | MACCS 167 (10,407)',
                   'keep': f'{LO} <= frequency <= {HI}, all structures'}, t0, {'threshold_margin': margin})
    print(f'{len(bits)} bits from {n:,} structures -> {out} ({time.time() - t0:.0f}s); margin {margin}')


if __name__ == '__main__':
    main()
