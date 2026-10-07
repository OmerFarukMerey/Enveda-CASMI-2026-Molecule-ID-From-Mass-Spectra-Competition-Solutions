"""Match train rows against GNPS-NIST14-MATCHES so no NIST-derived spectrum enters any fm-adapt export.

A row matches a library spectrum when both have the same ion mode, |precursor Δ| ≤ 0.1 Da, the same number of peaks
after cleaning (both sides by `isoranker.spectra.preprocess`), and the m/z of their up-to-8 most intense peaks agree
pairwise within 0.01 Da after sorting by m/z. The whole-spectrum peak count is what separates a re-deposited copy of
a library spectrum from a different lab's spectrum of the same compound, whose top fragments coincide just as well.
The library is indexed by (mode, rounded precursor); a lookup scans the neighbouring integer bins so a 0.1 Da window
that straddles a rounding boundary is still covered.
"""
import math

import numpy as np
from isoranker.spectra import preprocess

PRECURSOR_TOL_DA = 0.1
PEAK_TOL_DA = 0.01
TOP_PEAKS = 8


def ion_mode(text):
    """1 positive, 0 negative, None unknown, from a GNPS IONMODE value (e.g. 'Positive', 'Positive-20eV')."""
    t = (text or '').strip().lower()
    if t.startswith('pos'):
        return 1
    if t.startswith('neg'):
        return 0
    return None


def parse_mgf(lines):
    """Spectra of an MGF text: list of {'title', 'mode', 'precursor', 'mz', 'it'} (raw peaks, float64)."""
    out, meta, peaks, inside = [], {}, [], False
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line == 'BEGIN IONS':
            meta, peaks, inside = {}, [], True
        elif line == 'END IONS':
            if inside:
                arr = np.asarray(peaks, dtype=np.float64).reshape(-1, 2)
                pepmass = meta.get('PEPMASS', '').split()
                out.append({'title': meta.get('TITLE', ''), 'mode': ion_mode(meta.get('IONMODE')),
                            'precursor': float(pepmass[0]) if pepmass else float('nan'),
                            'mz': arr[:, 0], 'it': arr[:, 1]})
            inside = False
        elif inside:
            if '=' in line and not line[0].isdigit():
                key, value = line.split('=', 1)
                meta[key.strip().upper()] = value.strip()
            else:
                parts = line.split()
                peaks.append((float(parts[0]), float(parts[1])))
    return out


def signature(mz, it, k=TOP_PEAKS):
    """m/z (float64, ascending) of the k most intense peaks of a cleaned spectrum; ties go to the lower m/z."""
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    if mz.size > k:
        top = np.lexsort((mz, -it))[:k]
        mz = mz[top]
    return np.sort(mz)


def same_signature(a, b, tol=PEAK_TOL_DA):
    """Same length and pairwise |Δm/z| ≤ tol (signatures are sorted)."""
    return a.size == b.size and a.size > 0 and bool(np.all(np.abs(a - b) <= tol))


class LibraryIndex:
    """GNPS-NIST14-MATCHES spectra keyed by (mode, round(precursor)); entries are (precursor, n_peaks, signature)."""

    def __init__(self, spectra, precursor_tol=PRECURSOR_TOL_DA, peak_tol=PEAK_TOL_DA, k=TOP_PEAKS):
        self.precursor_tol, self.peak_tol, self.k = precursor_tol, peak_tol, k
        self.bins = {}
        self.skipped = {'unknown_mode': 0, 'bad_precursor': 0, 'no_peaks': 0}
        for s in spectra:
            if s['mode'] is None:
                self.skipped['unknown_mode'] += 1
                continue
            if not math.isfinite(s['precursor']):
                self.skipped['bad_precursor'] += 1
                continue
            mz, it = preprocess(s['mz'], s['it'], s['precursor'])
            if mz.size == 0:
                self.skipped['no_peaks'] += 1
                continue
            key = (int(s['mode']), round(s['precursor']))
            self.bins.setdefault(key, []).append((float(s['precursor']), int(mz.size), signature(mz, it, k)))
        self.size = sum(len(v) for v in self.bins.values())
        self._sorted = {m: np.sort(np.array([e[0] for (mode, _), v in self.bins.items() if mode == m for e in v]))
                        for m in (0, 1)}

    def near_precursor(self, modes, precursors):
        """Bool mask: some library spectrum of the same mode lies within precursor_tol (vectorised pre-filter)."""
        modes = np.asarray(modes)
        precursors = np.asarray(precursors, dtype=np.float64)
        out = np.zeros(precursors.size, dtype=bool)
        for m, lib in self._sorted.items():
            sel = (modes == m) & np.isfinite(precursors)
            if not lib.size or not sel.any():
                continue
            p = precursors[sel]
            j = np.clip(np.searchsorted(lib, p), 1, lib.size - 1) if lib.size > 1 else np.zeros(p.size, np.int64)
            d = np.abs(lib[j] - p)
            if lib.size > 1:
                d = np.minimum(d, np.abs(lib[j - 1] - p))
            out[np.flatnonzero(sel)] = d <= self.precursor_tol
        return out

    def matches(self, mode, precursor, mz, it):
        """True if the cleaned spectrum (mz, it) at `precursor` matches any library spectrum of `mode`."""
        if mz.size == 0 or not math.isfinite(precursor):
            return False
        sig = signature(mz, it, self.k)
        centre = round(precursor)
        for b in (centre - 1, centre, centre + 1):
            for p, n, lib_sig in self.bins.get((int(mode), b), ()):
                if n == mz.size and abs(p - precursor) <= self.precursor_tol and \
                        same_signature(sig, lib_sig, self.peak_tol):
                    return True
        return False


def match_rows(index, row_index, modes, precursors, store):
    """Sorted int64 row_index values whose stored (already preprocessed) peaks match the library."""
    row_index = np.asarray(row_index, dtype=np.int64)
    modes = np.asarray(modes)
    precursors = np.asarray(precursors, dtype=np.float64)
    hits = []
    for i in np.flatnonzero(index.near_precursor(modes, precursors)):
        mz, it = store.get(int(row_index[i]))
        if index.matches(int(modes[i]), float(precursors[i]), np.asarray(mz), np.asarray(it)):
            hits.append(int(row_index[i]))
    return np.array(sorted(hits), dtype=np.int64)
