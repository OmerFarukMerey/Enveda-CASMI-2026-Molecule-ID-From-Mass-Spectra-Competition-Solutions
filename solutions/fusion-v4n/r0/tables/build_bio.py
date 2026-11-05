"""Engine-2 ChEBI + LIPID MAPS table (`bio_fp.npy`, `bio_mass.npy`, `bio_meta.pkl`, `bio_structures.parquet`) from the two SDFs.

Drop-in for sergiomalv/casmi-chebi-lmsd-structures (the folder the engine reads). Its card states the steps in prose; the
rules below reproduce its row set and SMILES (see README.md for the measured agreement):
1. SDF records in file order, ChEBI first, then LMSD; RDKit 2026.03.3 `MolFromMolBlock` (sanitised); drop records that do
   not parse, have no atoms, contain a dummy atom (R group, atomic number 0) or any isotope label;
2. `rdMolStandardize.LargestFragmentChooser(preferOrganic=True)`, then `rdMolStandardize.Uncharger()`; drop if it raises;
3. drop structures without carbon; SMILES = MolToSmiles of the standardised mol; drop if that SMILES does not parse again;
4. key = first 14 characters of the standard InChIKey of the standardised mol (not tautomer-canonical);
5. one row per key, the first record (ChEBI before LMSD, file order); keys in the COCONUT table (`coco_meta.pkl`) dropped;
   no mass range and no training-key filter (the source card uses no competition data; the engine removes keys already in
   the COCONUT table and lets these rows win over training structures);
6. fingerprint and mass = casmi_engine.fp_and_mass(SMILES) with `fp_bits.npy`; row order = record order (not mass-sorted,
   as in the original; the engine sorts the merged pool).
Outputs: bio_fp.npy uint8[N, 867], bio_mass.npy float64[N], bio_meta.pkl {keys, smiles, source, src_id, star} (lists),
bio_structures.parquet (inchikey14, smiles, source, source_id, chebi_star, monoisotopic_mass), BUILD.json.

usage: python solutions/fusion-v4n/r0/tables/build_bio.py [--chebi SDF.GZ] [--lmsd SDF.ZIP] [--coconut-meta PKL] [--fp-bits NPY] [--out DIR]
"""
from __future__ import annotations

import argparse
import gzip
import io
import os
import re
import sys
import time
import zipfile
from collections import Counter
from contextlib import contextmanager

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

SOURCES = (('ChEBI', 'ChEBI ID'), ('LIPID MAPS LMSD', 'LM_ID'))


@contextmanager
def _open_sdf(path):
    if path.endswith('.zip'):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith('.sdf')]
            if len(names) != 1:
                raise ValueError(f'{path}: expected one .sdf member, found {names}')
            with io.TextIOWrapper(z.open(names[0]), encoding='utf-8', errors='replace') as fh:
                yield fh
    elif path.endswith('.gz'):
        with gzip.open(path, 'rt', encoding='utf-8', errors='replace') as fh:
            yield fh
    else:
        with open(path, encoding='utf-8', errors='replace') as fh:
            yield fh


def sdf_records(path, id_field):
    """(record id, STAR field or '', molblock) per SDF record, in file order."""
    pid = re.compile(rf'^> +<{re.escape(id_field)}>[^\n]*\n([^\n]*)', re.M)
    pst = re.compile(r'^> +<STAR>[^\n]*\n([^\n]*)', re.M)
    with _open_sdf(path) as fh:
        lines = []
        for line in fh:
            if not line.startswith('$$$$'):
                lines.append(line)
                continue
            rec = ''.join(lines); lines = []
            end = rec.find('M  END')
            m = pid.search(rec, max(end, 0)); s = pst.search(rec, max(end, 0))
            yield (m.group(1).strip() if m else ''), (s.group(1).strip() if s else ''), (rec[:end + 6] if end >= 0 else '')


def standardize(block):
    """(status, key, smiles); status 'ok' or the first rule the record fails."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize as S
    if not block.strip():
        return 'empty', '', ''
    try:
        m = Chem.MolFromMolBlock(block)
    except Exception:
        m = None
    if m is None:
        return 'parse', '', ''
    if m.GetNumAtoms() == 0:
        return 'empty', '', ''
    if any(a.GetAtomicNum() == 0 for a in m.GetAtoms()):
        return 'dummy', '', ''
    if any(a.GetIsotope() != 0 for a in m.GetAtoms()):
        return 'isotope', '', ''
    try:
        x = S.Uncharger().uncharge(S.LargestFragmentChooser(preferOrganic=True).choose(m))
    except Exception:
        return 'standardise', '', ''
    if not any(a.GetAtomicNum() == 6 for a in x.GetAtoms()):
        return 'no_carbon', '', ''
    try:
        smi = Chem.MolToSmiles(x)
        if Chem.MolFromSmiles(smi) is None:
            return 'reparse', '', ''
        k = Chem.MolToInchiKey(x)[:14]
    except Exception:
        return 'standardise', '', ''
    if len(k) != 14:
        return 'inchikey', '', ''
    return 'ok', k, smi


def _std_chunk(blocks):
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')
    return [standardize(b) for b in blocks]


def build(records, exclude: set, bits, workers: int):
    """records: [(source, record id, star, molblock)] in order -> table dict and counts (pure; tests use it)."""
    res = C.parallel_map(_std_chunk, [r[3] for r in records], workers, chunk=1000)
    status = {s: Counter() for s, _ in SOURCES}
    rows: dict = {}
    dup = Counter()
    for (src, rid, star, _), (st, k, smi) in zip(records, res):
        status.setdefault(src, Counter())[st] += 1
        if st != 'ok':
            continue
        if k in rows:
            dup[src] += 1
        else:
            rows[k] = (smi, src, rid, star if src == 'ChEBI' else '')
    keys = [k for k in rows if k not in exclude]
    ok, fp, mass = C.pack_table(C.fingerprint_all([rows[k][0] for k in keys], bits, workers), len(bits))
    keys = [k for k, g in zip(keys, ok) if g]
    T = {'fp': fp, 'mass': mass, 'keys': keys, 'smiles': [rows[k][0] for k in keys], 'source': [rows[k][1] for k in keys],
         'src_id': [rows[k][2] for k in keys], 'star': [rows[k][3] for k in keys]}
    counts = {'records': {s: dict(sorted(c.items())) for s, c in status.items()}, 'duplicate_key_records': dict(dup),
              'unique_keys': len(rows), 'excluded_coconut_keys': len(rows) - len(ok), 'fingerprint_failed': int((~ok).sum()),
              'rows': len(keys), 'rows_by_source': dict(Counter(T['source']))}
    return T, counts


def write(T, out: str):
    import pyarrow as pa, pyarrow.parquet as pq
    os.makedirs(out, exist_ok=True)
    p = {n: os.path.join(out, n) for n in ('bio_fp.npy', 'bio_mass.npy', 'bio_meta.pkl', 'bio_structures.parquet')}
    np.save(p['bio_fp.npy'], T['fp'])
    np.save(p['bio_mass.npy'], T['mass'])
    C.save_meta(p['bio_meta.pkl'], {k: list(T[k]) for k in ('keys', 'smiles', 'source', 'src_id', 'star')})
    pq.write_table(pa.table({'inchikey14': T['keys'], 'smiles': T['smiles'], 'source': T['source'], 'source_id': T['src_id'],
                             'chebi_star': T['star'], 'monoisotopic_mass': T['mass']}), p['bio_structures.parquet'])
    return list(p.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--chebi', default=os.path.join(C.EXT, 'chebi-2026-09-09', 'chebi.sdf.gz'))
    ap.add_argument('--lmsd', default=os.path.join(C.EXT, 'lmsd-2026-09-30', 'LMSD.sdf.zip'))
    ap.add_argument('--coconut-meta', default=os.path.join(C.out_dir('coco'), 'coco_meta.pkl'))
    ap.add_argument('--fp-bits', default=os.path.join(C.out_dir('coco'), 'fp_bits.npy'))
    ap.add_argument('--out', default=C.out_dir('bio'))
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    a = ap.parse_args()
    t0 = time.time()
    C.check_rdkit()
    bits = np.load(a.fp_bits, allow_pickle=False)
    recs = [(src, rid, star, blk) for (src, field), path in zip(SOURCES, (a.chebi, a.lmsd))
            for rid, star, blk in sdf_records(path, field)]
    T, counts = build(recs, set(C.load_meta(a.coconut_meta)['keys']), bits, a.workers)
    outs = write(T, a.out)
    C.write_build(a.out, {'chebi': a.chebi, 'lmsd': a.lmsd, 'coconut_meta': a.coconut_meta, 'fp_bits': a.fp_bits}, outs,
                  counts,
                  {'parse': 'MolFromMolBlock (sanitised); drop empty, dummy atoms, isotopes',
                   'standardise': 'LargestFragmentChooser(preferOrganic=True) -> Uncharger', 'require': 'carbon; SMILES reparses',
                   'key': 'MolToInchiKey(standardised mol)[:14], standard, not tautomer-canonical',
                   'dedup': 'first record per key, ChEBI then LMSD, file order', 'exclude': 'keys in coco_meta.pkl',
                   'fingerprint': 'casmi_engine.fp_and_mass with fp_bits.npy', 'order': 'record order'}, t0)
    print(f"bio rows {counts['rows']:,} {counts['rows_by_source']} -> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == '__main__':
    main()
