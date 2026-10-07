"""Tests for build_structures and isoranker.rowinfo: tautomer grouping, drop reasons, conflict duplicates, determinism."""
import hashlib
import math

import build_structures
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from isoranker.constants import INSTR_ORBITRAP, INSTR_OTHER, INSTR_QTOF, INSTR_TIMSTOF
from isoranker.rowinfo import dense_groups, drop_reason, instrument_family, mean_ce

TRAIN_SCHEMA = pa.schema([
    ('inchikey14', pa.string()), ('normalized_smiles', pa.string()), ('ingest_lib', pa.string()),
    ('adduct', pa.string()), ('ionization_mode', pa.string()), ('instrument_type', pa.string()),
    ('collision_energy_ev', pa.list_(pa.float64())), ('precursor_mz', pa.float64()),
    ('precursor_error_ppm', pa.float64()), ('ms2_mzs', pa.list_(pa.float64())),
    ('ms2_normalized_intensities', pa.list_(pa.float64())),
])


def _row(key, smiles, adduct='[M+H]+', ppm=1.0, spec=None, lib='gnps', instr='Orbitrap'):
    mz, it = spec if spec is not None else ([100.0 + len(key)], [1.0])
    return {
        'inchikey14': key, 'normalized_smiles': smiles, 'ingest_lib': lib, 'adduct': adduct,
        'ionization_mode': 'positive', 'instrument_type': instr, 'collision_energy_ev': [20.0, 40.0],
        'precursor_mz': 96.04, 'precursor_error_ppm': ppm, 'ms2_mzs': mz, 'ms2_normalized_intensities': it,
    }


SHARED = ([50.0, 78.0], [0.5, 1.0])
WITHIN = ([60.0, 79.0], [0.2, 1.0])
ROWS = [
    _row('HYDROXYPYRIDA', 'Oc1ccccn1', spec=SHARED),           # 0 tautomer A
    _row('PYRIDONEXXXXB', 'O=c1cccc[nH]1', spec=WITHIN),       # 1 tautomer B (same group as 0)
    _row('BENZENEXXXXXC', 'c1ccccc1', spec=SHARED),            # 2 other group, shares spectrum with 0
    _row('HYDROXYPYRIDA', 'Oc1ccccn1', spec=WITHIN),           # 3 same group as 1, same spectrum -> kept
    _row('BADSMILESXXXD', 'not_a_smiles', adduct='[M+X]+'),    # 4 bad_smiles beats adduct
    _row('BENZENEXXXXXC', 'c1ccccc1', adduct='[M+X]+', ppm=99.0, spec=([1.0], [1.0])),  # 5 adduct beats ppm
    _row('BENZENEXXXXXC', 'c1ccccc1', ppm=None, spec=([2.0], [1.0])),   # 6 ppm NaN
    _row('BENZENEXXXXXC', 'c1ccccc1', ppm=-20.0, spec=([3.0], [1.0])),  # 7 boundary kept
    _row('BENZENEXXXXXC', 'c1ccccc1', ppm=20.01, spec=([4.0], [1.0])),  # 8 dropped
]


@pytest.fixture
def train(tmp_path):
    path = tmp_path / 'train.parquet'
    pq.write_table(pa.Table.from_pylist(ROWS, schema=TRAIN_SCHEMA), path, row_group_size=4)
    return path


def _build(train, out):
    assert build_structures.main(['--train', str(train), '--out', str(out), '--workers', '1']) == 0
    return pq.read_table(out / 'structures.parquet'), pq.read_table(out / 'rows.parquet')


def test_schemas_and_tautomer_grouping(train, tmp_path):
    structures, rows = _build(train, tmp_path / 'out')
    assert structures.schema.equals(build_structures.STRUCTURES_SCHEMA)
    assert rows.schema.equals(build_structures.ROWS_SCHEMA)
    s = {r['inchikey14']: r for r in structures.to_pylist()}
    assert list(s) == sorted(s)
    a, b, c = s['HYDROXYPYRIDA'], s['PYRIDONEXXXXB'], s['BENZENEXXXXXC']
    assert a['ikey'] == b['ikey'] and a['group'] == b['group'] != c['group']
    assert s['BADSMILESXXXD']['ikey'] is None
    assert sorted({r['group'] for r in s.values()}) == list(range(3))
    # BADSMILESXXXD (alone) < BENZENE < HYDROXY..., the tautomers' smallest member is their ikey or HYDROXY...
    assert s['BADSMILESXXXD']['group'] == 0 and c['group'] == 1 and a['group'] == 2
    assert a['n_rows'] == 2 and c['n_rows'] == 5 and c['libs'] == 'gnps'
    assert rows.column('row_index').to_pylist() == list(range(len(ROWS)))


def test_drop_reasons_and_conflicts(train, tmp_path):
    _, rows = _build(train, tmp_path / 'out')
    reasons = rows.column('drop_reason').to_pylist()
    assert reasons == ['conflict_dup', '', 'conflict_dup', '', 'bad_smiles', 'adduct', 'ppm', '', 'ppm']
    assert rows.column('keep').to_pylist() == [r == '' for r in reasons]
    assert math.isnan(rows.column('precursor_error_ppm')[6].as_py())
    assert rows.column('adduct_idx').to_pylist()[4:6] == [-1, -1]
    assert rows.column('adduct_idx')[0].as_py() == 0


def test_drop_reason_precedence():
    assert drop_reason(None, '[M+X]+', 99.0) == 'bad_smiles'
    assert drop_reason('K', '[M+X]+', 99.0) == 'adduct'
    assert drop_reason('K', '[M+H]+', float('nan')) == 'ppm'
    assert drop_reason('K', '[M+H]+', None) == 'ppm'
    assert drop_reason('K', '[M+H]+', 20.0) == ''
    assert drop_reason('K', '[M-H]-', -20.01) == 'ppm'


def test_instrument_family():
    assert instrument_family(None, 'enveda-180') == INSTR_TIMSTOF
    assert instrument_family('Orbitrap Exploris', 'gnps') == INSTR_ORBITRAP
    assert instrument_family('LC-ESI-QTOF', 'gnps') == INSTR_QTOF
    assert instrument_family('timsTOF Pro', 'gnps') == INSTR_TIMSTOF
    assert instrument_family(None, 'gnps') == INSTR_OTHER


def test_mean_ce():
    assert mean_ce([10.0, 30.0]) == (20.0, 2)
    for empty in (None, []):
        ce, n = mean_ce(empty)
        assert math.isnan(ce) and n == 0


def test_dense_groups_orders_by_smallest_member():
    groups = dense_groups([('Z', 'B'), ('C', None), ('Y', 'Z'), ('A', 'A')])
    assert groups == {'A': 0, 'B': 1, 'Y': 1, 'Z': 1, 'C': 2}


def test_deterministic(train, tmp_path):
    _build(train, tmp_path / 'a')
    _build(train, tmp_path / 'b')
    for name in ('structures.parquet', 'rows.parquet'):
        da = hashlib.sha256((tmp_path / 'a' / name).read_bytes()).hexdigest()
        db = hashlib.sha256((tmp_path / 'b' / name).read_bytes()).hexdigest()
        assert da == db
