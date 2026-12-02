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
