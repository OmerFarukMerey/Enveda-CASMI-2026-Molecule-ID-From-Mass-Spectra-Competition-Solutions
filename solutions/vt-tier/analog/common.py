"""Shared helpers for training and evaluating the analog ranker: cached library, structure exclusion, per-query features.

The candidate generation and features are V66AG's own functions (analog_core.py, unchanged); this module only adds a
library cache, a library view without chosen structures (held-out answers) and the query/feature plumbing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'tools'))
import analog_core as ac  # noqa: E402
from paths import DATA, REPO  # noqa: E402

CACHE = REPO / 'scratch/analog/library'
TRAIN = DATA / 'raw/train.parquet'


def load_library() -> ac.Library:
    """train.parquet minus enveda-180, as V66AG builds it, cached in library_from_npz's format."""
    prefix = str(CACHE)
    if not Path(prefix + '.npz').exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        lib = ac.library_from_parquet(str(TRAIN))
        np.savez(prefix + '.npz', prec=lib.prec, struct=lib.struct, adduct=lib.adduct, off=lib.off, mz=lib.mz, it=lib.it)
        lib.structs[['ik14', 'smiles']].to_parquet(prefix + '_structs.parquet')
        pd.DataFrame({'name': list(lib.add_codes), 'code': list(lib.add_codes.values())}).to_parquet(
            prefix + '_adducts.parquet')
        return lib
    return ac.library_from_npz(prefix)


def without(lib: ac.Library, ik14s) -> ac.Library:
    """The same library with every spectrum of the given structures (raw InChIKey14) removed."""
    drop = set(ik14s)
    bad = lib.structs.ik14.isin(drop).to_numpy()
    keep = ~bad[lib.struct]
    rows = np.flatnonzero(keep)
    lens = np.diff(lib.off)[rows]
    off = np.concatenate([[0], np.cumsum(lens)])
    idx = np.concatenate([np.arange(lib.off[r], lib.off[r + 1]) for r in rows]) if len(rows) else np.zeros(0, int)
    return ac.Library(lib.prec[rows], lib.struct[rows], lib.adduct[rows], off.astype(np.int64), lib.mz[idx], lib.it[idx],
                      lib.structs, lib.add_codes)


EXTLIB = 'taeyangg4/casmi26-extlib-gnps-full'
MASSBANK = 'samartalwar/casmi-2026-spectral-library-massbankharmonized'


def _ext_rows():
    """(raw InChIKey14, smiles, adduct, precursor, mz, it) of ExtLib A without NIST rows and MassBank without the CASMI
    subset, intensities as relative intensities (ExtLib stores sqrt(intensity/max))."""
    from paths import dataset_file
    meta = pd.read_parquet(dataset_file(EXTLIB, 'ext_meta.parquet'))
    mz_all = np.load(dataset_file(EXTLIB, 'ext_mz.npy'), mmap_mode='r')
    in_all = np.load(dataset_file(EXTLIB, 'ext_in.npy'), mmap_mode='r')
    keep = ~meta.source_library.astype(str).str.contains('NIST', case=False, na=False).to_numpy()
    for i in np.flatnonzero(keep):
        r = meta.iloc[i]
        m, it = np.asarray(mz_all[i], np.float64), np.asarray(in_all[i], np.float64) ** 2
        ok = (m > 0) & (it > 0)
        yield str(r.inchikey14), str(r.normalized_smiles), str(r.adduct), float(r.precursor_mz), m[ok], it[ok]
    mb = pd.read_parquet(dataset_file(MASSBANK, 'spectra.parquet'),
                         columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
    mb = mb[(~mb.is_casmi_subset.astype(bool)) & mb.smiles.notna()]
    for r in mb.itertuples(index=False):
        mode = 1 if 'pos' in str(r.ion_mode).lower() else -1
        k = ac.ik14(r.smiles)
        if k:
            yield k, str(r.smiles), '[M+H]+' if mode == 1 else '[M-H]-', float(r.exact_mass) + 1.007276 * mode, \
                np.asarray(r.mzs, np.float64), np.asarray(r.intensities, np.float64)


def load_extended_library() -> ac.Library:
    """The deployed library plus ExtLib (no NIST rows) and MassBank (no CASMI subset), cached like load_library."""
    prefix = str(CACHE) + '_ext'
    if Path(prefix + '.npz').exists():
        return ac.library_from_npz(prefix)
    base = load_library()
    sidx = {k: i for i, k in enumerate(base.structs.ik14)}
    smiles = list(base.structs.smiles)
    aidx = dict(base.add_codes)
    prec, struct, add, mzl, itl = [base.prec], [base.struct], [base.adduct], [], []
    offs = list(base.off)
    for k, smi, adduct, p, m, it in _ext_rows():
        m, i = ac.top_peaks(m, it, p)
        if len(m) < 3:
            continue
        s = sidx.get(k)
        if s is None:
            s = sidx[k] = len(smiles)
            smiles.append(smi)
        prec.append(np.array([p]))
        struct.append(np.array([s], np.int32))
        add.append(np.array([aidx.setdefault(adduct, len(aidx))], np.int16))
        mzl.append(m)
        itl.append(i)
        offs.append(offs[-1] + len(m))
    structs = pd.DataFrame({'ik14': list(sidx), 'smiles': smiles})
    lib = ac.Library(np.concatenate(prec), np.concatenate(struct).astype(np.int32), np.concatenate(add).astype(np.int16),
                     np.array(offs, np.int64), np.concatenate([base.mz] + mzl), np.concatenate([base.it] + itl),
                     structs.assign(mass=ac.struct_masses(structs.smiles)), aidx)
    np.savez(prefix + '.npz', prec=lib.prec, struct=lib.struct, adduct=lib.adduct, off=lib.off, mz=lib.mz, it=lib.it)
    structs.to_parquet(prefix + '_structs.parquet')
    pd.DataFrame({'name': list(aidx), 'code': list(aidx.values())}).to_parquet(prefix + '_adducts.parquet')
    return lib


def qspecs_of(frame: pd.DataFrame) -> list:
    """V66AG's query: spectra sorted by base-peak intensity, top_peaks, at least 3 peaks."""
    if 'base_peak_intensity' in frame:
        frame = frame.sort_values('base_peak_intensity', ascending=False)
    out = []
    for r in frame.itertuples(index=False):
        m, i = ac.top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz)
        if len(m) >= 3:
            out.append((r.adduct, float(r.precursor_mz), m, i))
    return out


def query_features(lib: ac.Library, q, exclude_struct: int = -1, frag_cache=None):
    """(direct match score, feature frame without FP columns) for one query; None when there is no candidate."""
    if not q:
        return 0.0, None
    dm, _ = ac.direct_match(lib, q, exclude_struct)
    nb = ac.neighbours(lib, q, exclude_struct)
    cands = ac.generate_candidates(lib, nb) if nb else None
    if cands is None or cands.empty:
        return dm, None
    return dm, ac.features(cands, q, frag_cache=frag_cache if frag_cache is not None else {})
