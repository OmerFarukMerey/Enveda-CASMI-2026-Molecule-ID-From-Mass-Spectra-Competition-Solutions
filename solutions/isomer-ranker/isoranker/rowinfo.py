"""Per-row helpers for the structures builder: instrument family, collision energy, drop reason, spectrum digest, groups."""
import hashlib
import math

import numpy as np

from isoranker.constants import (
    ADDUCT_INDEX,
    INSTR_ORBITRAP,
    INSTR_OTHER,
    INSTR_QTOF,
    INSTR_TIMSTOF,
    MAX_ABS_PRECURSOR_PPM,
    TIMSTOF_LIBS,
)

_ORBITRAP_WORDS = ('orbitrap', 'qft', 'ftms', 'hybrid ft', 'itft', 'exactive')


def instrument_family(instrument_type, ingest_lib):
    """INSTR_* code: TIMSTOF_LIBS force timsTOF, otherwise keyword matching on the instrument text."""
    if ingest_lib in TIMSTOF_LIBS:
        return INSTR_TIMSTOF
    text = (instrument_type or '').lower()
    if 'timstof' in text:
        return INSTR_TIMSTOF
    if any(w in text for w in _ORBITRAP_WORDS):
        return INSTR_ORBITRAP
    if 'tof' in text:
        return INSTR_QTOF
    return INSTR_OTHER


def mean_ce(values):
    """(mean collision energy, number of values); (nan, 0) for None or empty."""
    if values is None or len(values) == 0:
        return math.nan, 0
    return float(np.float32(np.mean(np.asarray(values, dtype=np.float64)))), len(values)


def drop_reason(ikey, adduct, ppm):
    """First matching cleaning reason: '' (keep), 'bad_smiles', 'adduct', 'ppm'."""
    if ikey is None:
        return 'bad_smiles'
    if adduct not in ADDUCT_INDEX:
        return 'adduct'
    if ppm is None or math.isnan(ppm) or abs(ppm) > MAX_ABS_PRECURSOR_PPM:
        return 'ppm'
    return ''


def spectrum_digest(mz, it):
    """16-byte blake2b of the float64 m/z and intensity arrays (byte-identical spectra share a digest)."""
    payload = np.asarray(mz, np.float64).tobytes() + b'|' + np.asarray(it, np.float64).tobytes()
    return hashlib.blake2b(payload, digest_size=16).digest()


def _find(parent, x):
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != root:
        parent[x], x = root, parent[x]
    return root


def dense_groups(pairs):
    """Union-find over string pairs (b may be None); {node: group id}, ids dense from 0 by each group's smallest member."""
    parent = {}
    for a, b in pairs:
        parent.setdefault(a, a)
        if b is None:
            continue
        parent.setdefault(b, b)
        ra, rb = _find(parent, a), _find(parent, b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    smallest = {}
    for node in parent:
        root = _find(parent, node)
        if root not in smallest or node < smallest[root]:
            smallest[root] = node
    order = {root: i for i, root in enumerate(sorted(smallest, key=smallest.__getitem__))}
    return {node: order[_find(parent, node)] for node in parent}
