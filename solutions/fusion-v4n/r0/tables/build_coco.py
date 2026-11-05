"""Engine-2 COCONUT candidate table (`coco_fp.npy`, `coco_mass.npy`, `coco_meta.pkl`, + `fp_bits.npy`) from the COCONUT CSV.

Drop-in for prvsiyan/coconut-casmi26-candidates. Rules (inferred from the public table; with COCONUT lite 09-2026 they give
its key set except 387 keys that this release no longer holds as neutral single-fragment records, and no extra key):
1. RDKit 2026.03.3 parses `canonical_smiles` (file order); unparsable rows are dropped;
2. keep a single fragment, net formal charge 0, no isotope label, >= 5 heavy atoms and 100 <= ExactMolWt <= 1300 Da (no
   element filter, no neutralisation, no fragment picking: such records are dropped, not repaired). The isotope rule is
   ours, not the original's: the InChIKey first block ignores isotopes, so a labelled record (e.g. perdeuterated
   heptane) could otherwise stand for the key with a shifted mass; it removes 12 keys held only as labelled records;
3. key = first 14 characters of the standard InChIKey of that mol (not tautomer-canonical; the engine maps
   train.parquet `inchikey14` onto these keys);
4. keys in train.parquet `inchikey14` are dropped (the engine appends training structures itself);
5. one row per key: the first record in file order; SMILES = RDKit canonical SMILES of that record;
6. fingerprint and mass = casmi_engine.fp_and_mass(SMILES) with `fp_bits.npy` (common.fp_and_mass); rows sorted by mass
   (stable, so ties keep file order).
Outputs: coco_fp.npy uint8[N, 867], coco_mass.npy float64[N] ascending, coco_meta.pkl {'keys': object[N], 'smiles':
object[N], 'nbits': 6930}, fp_bits.npy (copied in: the engine reads fp_bits.npy from the folder of coco_fp.npy),
coco_sources.parquet (key, COCONUT identifier) and BUILD.json.

usage: python solutions/fusion-v4n/r0/tables/build_coco.py [--coconut ZIP_OR_CSV] [--train PATH] [--fp-bits NPY] [--out DIR]
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import zipfile
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

MASS_DA = (100.0, 1300.0)
MIN_HEAVY = 5


def standardize(smi):
    """(status, key, canonical smiles); status 'ok' or the first rule the record fails."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    try:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        if m is None:
            return 'parse', '', ''
        if len(Chem.GetMolFrags(m)) != 1:
            return 'fragments', '', ''
        if Chem.GetFormalCharge(m) != 0:
            return 'charge', '', ''
        if any(a.GetIsotope() != 0 for a in m.GetAtoms()):
            return 'isotope', '', ''
        if m.GetNumHeavyAtoms() < MIN_HEAVY:
            return 'heavy_atoms', '', ''
        if not MASS_DA[0] <= ExactMolWt(m) <= MASS_DA[1]:
            return 'mass', '', ''
        k = Chem.MolToInchiKey(m)[:14]
        if len(k) != 14:
            return 'inchikey', '', ''
        return 'ok', k, Chem.MolToSmiles(m)
    except Exception:
        return 'parse', '', ''


def _std_chunk(smis):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return [standardize(s) for s in smis]


def read_coconut(path):
    """(identifiers, canonical_smiles) in file order from the COCONUT CSV or its zip."""
    import pandas as pd
    cols = ['identifier', 'canonical_smiles']
    if path.endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith('.csv')]
            if len(names) != 1:
                raise ValueError(f'{path}: expected one CSV member, found {names}')
            with z.open(names[0]) as fh:
                df = pd.read_csv(fh, usecols=cols, dtype=str, keep_default_na=False)
    else:
        df = pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=False)
    return df.identifier.tolist(), df.canonical_smiles.tolist()


def build(ids, smiles, exclude: set, bits, workers: int):
    """Table arrays and counts from records in file order (pure: tests call it on synthetic inputs)."""
    status = Counter()
    rows: dict = {}
    dup = excl = 0
    for rid, (st, k, s) in zip(ids, C.parallel_map(_std_chunk, smiles, workers)):
        status[st] += 1
        if st != 'ok':
            continue
        if k in exclude:
            excl += 1
        elif k in rows:
            dup += 1
        else:
            rows[k] = (s, rid)
    keys = list(rows)
    smi = [rows[k][0] for k in keys]
    ok, fp, mass = C.pack_table(C.fingerprint_all(smi, bits, workers), len(bits))
    keys = [k for k, g in zip(keys, ok) if g]
    o = np.argsort(mass, kind='stable')
    T = {'fp': fp[o], 'mass': mass[o], 'keys': np.asarray(keys, dtype=object)[o],
         'smiles': np.asarray([rows[k][0] for k in keys], dtype=object)[o],
         'ids': [rows[keys[i]][1] for i in o]}
    counts = {'records': len(smiles), 'status': dict(sorted(status.items())), 'excluded_train_key_records': excl,
              'duplicate_key_records': dup, 'fingerprint_failed': int((~ok).sum()), 'rows': int(len(o))}
    return T, counts


def write(T, out: str, bits_path: str, nbits: int):
    import pyarrow as pa, pyarrow.parquet as pq
    os.makedirs(out, exist_ok=True)
    p = {n: os.path.join(out, n) for n in ('coco_fp.npy', 'coco_mass.npy', 'coco_meta.pkl', 'fp_bits.npy', 'coco_sources.parquet')}
    np.save(p['coco_fp.npy'], T['fp'])
    np.save(p['coco_mass.npy'], T['mass'])
    C.save_meta(p['coco_meta.pkl'], {'keys': T['keys'], 'smiles': T['smiles'], 'nbits': int(nbits)})
    if os.path.abspath(bits_path) != os.path.abspath(p['fp_bits.npy']):
        shutil.copyfile(bits_path, p['fp_bits.npy'])
    pq.write_table(pa.table({'key': T['keys'].tolist(), 'identifier': T['ids']}), p['coco_sources.parquet'])
    return list(p.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--coconut', default=os.path.join(C.EXT, 'coconut-2026-09', 'coconut_csv_lite-09-2026.zip'))
    ap.add_argument('--train', default=C.train_parquet())
    ap.add_argument('--fp-bits', default=os.path.join(C.out_dir('coco'), 'fp_bits.npy'))
    ap.add_argument('--out', default=C.out_dir('coco'))
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    a = ap.parse_args()
    t0 = time.time()
    C.check_rdkit()
    bits = np.load(a.fp_bits, allow_pickle=False)
    ids, smiles = read_coconut(a.coconut)
    T, counts = build(ids, smiles, C.train_keys(a.train), bits, a.workers)
    outs = write(T, a.out, a.fp_bits, len(bits))
    C.write_build(a.out, {'coconut': a.coconut, 'train': a.train, 'fp_bits': a.fp_bits}, outs, counts,
                  {'parse': 'RDKit MolFromSmiles(canonical_smiles)', 'fragments': 1, 'net_charge': 0, 'isotopes': 'none',
                   'min_heavy_atoms': MIN_HEAVY, 'exact_mass_da': list(MASS_DA),
                   'key': 'MolToInchiKey(mol)[:14], standard, not tautomer-canonical',
                   'exclude': 'train.parquet inchikey14', 'dedup': 'first record per key in file order',
                   'smiles': 'RDKit canonical', 'fingerprint': 'casmi_engine.fp_and_mass with fp_bits.npy',
                   'order': 'mass ascending, stable'}, t0)
    print(f"coco rows {counts['rows']:,} -> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == '__main__':
    main()
