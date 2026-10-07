"""Tests for spectra.preprocess, the CSR PeakStore and the build_peaks CLI on synthetic parquet."""
import hashlib
import json
import os

import build_peaks
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from isoranker.constants import MAX_PEAKS, PEAK_REL_FLOOR
from isoranker.spectra import PeakStore, preprocess, write_store


def test_above_precursor_cut_and_floor_after_cut():
    mz = [100.0, 201.4, 201.6, 250.0]
    it = [0.01, 0.5, 0.2, 1000.0]
    out_mz, out_rel = preprocess(mz, it, 200.0)
    np.testing.assert_allclose(out_mz, [100.0, 201.4], rtol=1e-6)
    # the huge peak above the precursor is gone before normalising, so 0.01 / 0.5 = 0.02 survives the floor
    np.testing.assert_allclose(out_rel.astype(np.float64), [0.02, 1.0], rtol=1e-3)


def test_relative_floor_boundary():
    out_mz, _ = preprocess([10.0, 20.0, 30.0], [1.0, PEAK_REL_FLOOR, PEAK_REL_FLOOR * 0.999], 100.0)
    np.testing.assert_allclose(out_mz, [10.0, 20.0])


def test_top_peaks_with_tie_toward_lower_mz():
    rng = np.random.default_rng(0)
    n = MAX_PEAKS + 40
    mz = rng.permutation(np.arange(n, dtype=np.float64) + 50.0)
    it = np.linspace(1.0, 0.5, n)
    # the last kept rank and the first dropped rank share an intensity; the lower m/z must win
    order = np.argsort(-it)
    tie = it[order[MAX_PEAKS - 1]]
    it[order[MAX_PEAKS]] = tie
    lo, hi = sorted((mz[order[MAX_PEAKS - 1]], mz[order[MAX_PEAKS]]))
    out_mz, out_rel = preprocess(mz, it, np.nan)
    assert out_mz.dtype == np.float32 and out_rel.dtype == np.float16
    assert out_mz.size == MAX_PEAKS
    assert np.all(np.diff(out_mz) > 0)
    assert out_rel.max() == 1.0
    assert lo in out_mz and hi not in out_mz
    expected = set(mz[it > tie]) | {lo}
    assert set(out_mz.astype(np.float64)) == expected


def test_invalid_values_removed_and_empty_results():
    out_mz, out_rel = preprocess([1.0, 2.0, np.nan, 4.0, 5.0, np.inf], [1.0, 0.0, 1.0, -1.0, np.nan, 1.0], 100.0)
    np.testing.assert_allclose(out_mz, [1.0])
    assert out_rel.tolist() == [1.0]
    for mz, it, prec in (([], [], 100.0), ([150.0, 160.0], [1.0, 2.0], 100.0), ([1.0], [0.0], 100.0)):
        out_mz, out_rel = preprocess(mz, it, prec)
        assert out_mz.size == 0 and out_rel.size == 0
        assert out_mz.dtype == np.float32 and out_rel.dtype == np.float16


def test_nan_precursor_keeps_all_mz():
    out_mz, _ = preprocess([10.0, 5000.0], [1.0, 1.0], np.nan)
    np.testing.assert_allclose(out_mz, [10.0, 5000.0])


def test_write_store_rejects_inconsistent_chunk(tmp_path):
    chunk = (np.zeros(3, np.float32), np.zeros(3, np.float16), np.array([1, 1], np.int64))
    with pytest.raises(ValueError):
        write_store(str(tmp_path), [chunk])


def _spectra(rng, n):
    rows = []
    for r in range(n):
        k = 0 if r % 7 == 3 else int(rng.integers(1, 200))
        prec = float(rng.uniform(100, 600))
        mz = rng.uniform(20, prec + 5, k).tolist()
        it = rng.exponential(1.0, k).tolist()
        rows.append((mz, it, prec))
    return rows


def _write_train(path, rows, group_size):
    schema = pa.schema([
        ('ms2_mzs', pa.list_(pa.float64())),
        ('ms2_normalized_intensities', pa.list_(pa.float64())),
        ('precursor_mz', pa.float64()),
    ])
    with pq.ParquetWriter(path, schema) as w:
        for a in range(0, len(rows), group_size):
            part = rows[a:a + group_size]
            w.write_table(pa.table({
                'ms2_mzs': [p[0] for p in part],
                'ms2_normalized_intensities': [p[1] for p in part],
                'precursor_mz': [p[2] for p in part],
            }, schema=schema))


def _digest(directory):
    return {n: hashlib.sha256(open(os.path.join(directory, n), 'rb').read()).hexdigest()
            for n in ('offsets.npy', 'mz.npy', 'it.npy')}


def test_build_peaks_round_trip_and_determinism(tmp_path):
    rows = _spectra(np.random.default_rng(1), 40)
    train = str(tmp_path / 'train.parquet')
    _write_train(train, rows, 15)
    assert pq.ParquetFile(train).metadata.num_row_groups == 3

    digests = []
    for run in ('a', 'b'):
        out = str(tmp_path / run)
        assert build_peaks.main(['--train', train, '--out', out, '--workers', '2']) == 0
        digests.append(_digest(os.path.join(out, 'peaks')))
    assert digests[0] == digests[1]

    directory = str(tmp_path / 'a' / 'peaks')
    store = PeakStore(directory)
    assert len(store) == len(rows)
    for i, (mz, it, prec) in enumerate(rows):
        exp_mz, exp_rel = preprocess(mz, it, prec)
        got_mz, got_rel = store.get(i)
        np.testing.assert_array_equal(got_mz, exp_mz)
        np.testing.assert_array_equal(got_rel, exp_rel)
    assert int(store.counts()[3]) == 0

    with open(os.path.join(directory, 'manifest.json')) as f:
        manifest = json.load(f)
    assert manifest['counts']['rows'] == len(rows)
    assert manifest['counts']['peaks'] == int(store.counts().sum())
    assert manifest['outputs'] == digests[0]


def test_build_peaks_limit_row_groups(tmp_path):
    rows = _spectra(np.random.default_rng(2), 30)
    train = str(tmp_path / 'train.parquet')
    _write_train(train, rows, 10)
    out = str(tmp_path / 'out')
    assert build_peaks.main(['--train', train, '--out', out, '--workers', '1', '--limit-row-groups', '2']) == 0
    assert len(PeakStore(os.path.join(out, 'peaks'))) == 20
