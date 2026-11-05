"""Engine-2 PubChemLite table (`pubchemlite_fp.npy`, `pubchemlite_mass.npy`, `pubchemlite_meta.pkl`) from the Zenodo CSV.

Drop-in for franciscoangulo/casmi26-pubchemlite-cc0-candidate-fingerprints. That table is fp_and_mass over
cosmicbe/casmi26-pubchemlite (`pubchemlite_filtered.csv`, sha256 4a2d111a...), which in turn is PubChemLite for
Exposomics 3.2.0 (Zenodo record 22143400, `PubChemLite_exposomics_20260828.csv`) restricted to 100 <= MonoisotopicMass
<= 1300, columns SMILES / FirstBlock / mass rounded to 6 decimals (445,038 of the 445,042 rows in range; the 4 others
are I2, HI, HIO and CH3I). Rules here:
1. CSV rows in file order with 100 <= MonoisotopicMass <= 1300 Da;
2. key = first 14 characters of the standard InChIKey RDKit 2026.03.3 computes from `SMILES` (counted against the CSV's
   `FirstBlock` in BUILD.json); rows whose SMILES does not parse are dropped; one row per key, the first;
3. keys in the COCONUT table (`coco_meta.pkl`) dropped; no training-key filter (as the original);
4. fingerprint = casmi_engine.fp_and_mass(SMILES) with `fp_bits.npy`, failures dropped; mass = the CSV's
   MonoisotopicMass at full precision (the original keeps 6 decimals); SMILES kept as in the CSV;
5. rows sorted by mass, stable.
Outputs: pubchemlite_fp.npy uint8[N, 867], pubchemlite_mass.npy float64[N] ascending, pubchemlite_meta.pkl {'keys':
object[N], 'smiles': object[N], 'nbits': 6930}, pubchemlite_sources.parquet (key, PubChem CID), BUILD.json.

usage: python solutions/fusion-v4n/r0/tables/build_pubchemlite.py [--pubchemlite CSV] [--coconut-meta PKL] [--fp-bits NPY] [--out DIR]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

MASS_DA = (100.0, 1300.0)
PCL = os.path.join(C.EXT, 'zenodo__pubchemlite-exposomics-20260828', 'PubChemLite_exposomics_20260828.csv')


def _key_chunk(smis):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    out = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(s) if isinstance(s, str) and s else None
            k = Chem.MolToInchiKey(m)[:14] if m is not None else ''
        except Exception:
            k = ''
        out.append(k if len(k) == 14 else '')
    return out


def read_pubchemlite(path):
    import pandas as pd
    df = pd.read_csv(path, usecols=['Identifier', 'FirstBlock', 'SMILES', 'MonoisotopicMass'],
                     dtype={'Identifier': str, 'FirstBlock': str, 'SMILES': str}, keep_default_na=False)
    return df.Identifier.tolist(), df.FirstBlock.tolist(), df.SMILES.tolist(), df.MonoisotopicMass.astype(float).to_numpy()


def build(cids, first_block, smiles, mono, exclude: set, bits, workers: int):
    """Table arrays and counts from CSV columns in file order (pure; tests use it)."""
    mono = np.asarray(mono, np.float64)
    inr = np.where((mono >= MASS_DA[0]) & (mono <= MASS_DA[1]))[0]
    keys = C.parallel_map(_key_chunk, [smiles[i] for i in inr], workers)
    st = Counter(); rows: dict = {}
    for i, k in zip(inr, keys):
        if not k:
            st['parse'] += 1; continue
        if k != first_block[i]:
            st['rdkit_key_differs_from_FirstBlock'] += 1
        if k in exclude:
            st['excluded_coconut'] += 1
        elif k in rows:
            st['duplicate_key'] += 1
        else:
            rows[k] = int(i)
    ks = list(rows)
    idx = [rows[k] for k in ks]
    ok, fp, _ = C.pack_table(C.fingerprint_all([smiles[i] for i in idx], bits, workers), len(bits))
    ks = [k for k, g in zip(ks, ok) if g]; idx = [i for i, g in zip(idx, ok) if g]
    mass = mono[idx]
    o = np.argsort(mass, kind='stable')
    T = {'fp': fp[o], 'mass': mass[o], 'keys': np.asarray(ks, dtype=object)[o],
         'smiles': np.asarray([smiles[i] for i in idx], dtype=object)[o], 'cid': [cids[idx[j]] for j in o]}
    counts = {'records': len(smiles), 'in_mass_range': int(len(inr)), 'status': dict(sorted(st.items())),
              'fingerprint_failed': int((~ok).sum()), 'rows': int(len(o))}
    return T, counts


def write(T, out: str, nbits: int):
    import pyarrow as pa, pyarrow.parquet as pq
    os.makedirs(out, exist_ok=True)
    p = {n: os.path.join(out, n) for n in ('pubchemlite_fp.npy', 'pubchemlite_mass.npy', 'pubchemlite_meta.pkl',
                                           'pubchemlite_sources.parquet')}
    np.save(p['pubchemlite_fp.npy'], T['fp'])
    np.save(p['pubchemlite_mass.npy'], T['mass'])
    C.save_meta(p['pubchemlite_meta.pkl'], {'keys': T['keys'], 'smiles': T['smiles'], 'nbits': int(nbits)})
    pq.write_table(pa.table({'key': T['keys'].tolist(), 'cid': T['cid']}), p['pubchemlite_sources.parquet'])
    return list(p.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pubchemlite', default=PCL)
    ap.add_argument('--coconut-meta', default=os.path.join(C.out_dir('coco'), 'coco_meta.pkl'))
    ap.add_argument('--fp-bits', default=os.path.join(C.out_dir('coco'), 'fp_bits.npy'))
    ap.add_argument('--out', default=C.out_dir('pcl'))
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    a = ap.parse_args()
    t0 = time.time()
    C.check_rdkit()
    bits = np.load(a.fp_bits, allow_pickle=False)
    T, counts = build(*read_pubchemlite(a.pubchemlite), set(C.load_meta(a.coconut_meta)['keys']), bits, a.workers)
    outs = write(T, a.out, len(bits))
    C.write_build(a.out, {'pubchemlite': a.pubchemlite, 'coconut_meta': a.coconut_meta, 'fp_bits': a.fp_bits}, outs, counts,
                  {'mass_filter': 'MonoisotopicMass in [100, 1300]', 'key': 'RDKit MolToInchiKey(MolFromSmiles(SMILES))[:14]',
                   'dedup': 'first row per key, file order', 'exclude': 'keys in coco_meta.pkl',
                   'fingerprint': 'casmi_engine.fp_and_mass with fp_bits.npy', 'mass': 'MonoisotopicMass (full precision)',
                   'smiles': 'CSV SMILES verbatim', 'order': 'mass ascending, stable'}, t0)
    print(f"pubchemlite rows {counts['rows']:,} -> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == '__main__':
    main()
