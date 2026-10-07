"""Peak preprocessing shared by train and test spectra, and the CSR peak store (offsets.npy, mz.npy, it.npy)."""
import os

import numpy as np

from isoranker.constants import MAX_PEAKS, PEAK_ABOVE_PRECURSOR_DA, PEAK_REL_FLOOR

_COPY_BLOCK = 1 << 24


def _empty():
    return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float16)


def preprocess(mz, it, precursor_mz):
    """Clean one spectrum: returns (m/z float32 ascending, relative intensity float16 with max exactly 1.0)."""
    mz = np.asarray(mz, dtype=np.float64).ravel()
    it = np.asarray(it, dtype=np.float64).ravel()
    if mz.shape != it.shape:
        raise ValueError(f'm/z and intensity lengths differ: {mz.size} != {it.size}')
    keep = np.isfinite(mz) & np.isfinite(it) & (it > 0)
    precursor_mz = float(precursor_mz) if precursor_mz is not None else float('nan')
    if np.isfinite(precursor_mz):
        keep &= mz <= precursor_mz + PEAK_ABOVE_PRECURSOR_DA
    mz, it = mz[keep], it[keep]
    if mz.size == 0:
        return _empty()
    rel = it / it.max()
    keep = rel >= PEAK_REL_FLOOR
    mz, rel = mz[keep], rel[keep]
    if mz.size > MAX_PEAKS:
        top = np.lexsort((mz, -rel))[:MAX_PEAKS]
        mz, rel = mz[top], rel[top]
    order = np.argsort(mz, kind='stable')
    return mz[order].astype(np.float32), rel[order].astype(np.float16)


class PeakStore:
    """Read-only memory-mapped CSR store: row i is mz[offsets[i]:offsets[i+1]], it[offsets[i]:offsets[i+1]]."""

    def __init__(self, directory):
        self.offsets = np.load(os.path.join(directory, 'offsets.npy'), mmap_mode='r')
        self.mz = np.load(os.path.join(directory, 'mz.npy'), mmap_mode='r')
        self.it = np.load(os.path.join(directory, 'it.npy'), mmap_mode='r')

    def __len__(self):
        return len(self.offsets) - 1

    def get(self, i):
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        return self.mz[a:b], self.it[a:b]

    def counts(self):
        return np.diff(self.offsets)


def _raw_to_npy(raw_path, npy_path, dtype, n):
    """Convert a headerless binary file of n values to .npy in bounded memory, then delete the raw file."""
    if n == 0:
        np.save(npy_path, np.empty(0, dtype=dtype))
    else:
        out = np.lib.format.open_memmap(npy_path, mode='w+', dtype=dtype, shape=(n,))
        src = np.memmap(raw_path, mode='r', dtype=dtype, shape=(n,))
        for a in range(0, n, _COPY_BLOCK):
            out[a:a + _COPY_BLOCK] = src[a:a + _COPY_BLOCK]
        out.flush()
        del src, out
    os.remove(raw_path)


def write_store(directory, chunks):
    """Stream (mz float32, it float16, lengths int64) chunks in row order into a PeakStore; returns total peaks."""
    os.makedirs(directory, exist_ok=True)
    mz_raw = os.path.join(directory, 'mz.raw')
    it_raw = os.path.join(directory, 'it.raw')
    lengths = []
    with open(mz_raw, 'wb') as fmz, open(it_raw, 'wb') as fit:
        for mz, it, n in chunks:
            mz = np.ascontiguousarray(mz, dtype=np.float32)
            it = np.ascontiguousarray(it, dtype=np.float16)
            n = np.asarray(n, dtype=np.int64)
            if mz.size != it.size or mz.size != int(n.sum()):
                raise ValueError('chunk payload sizes do not match its lengths')
            fmz.write(mz.tobytes())
            fit.write(it.tobytes())
            lengths.append(n)
    counts = np.concatenate(lengths) if lengths else np.empty(0, dtype=np.int64)
    offsets = np.zeros(counts.size + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    total = int(offsets[-1])
    np.save(os.path.join(directory, 'offsets.npy'), offsets)
    _raw_to_npy(mz_raw, os.path.join(directory, 'mz.npy'), np.float32, total)
    _raw_to_npy(it_raw, os.path.join(directory, 'it.npy'), np.float16, total)
    return total
