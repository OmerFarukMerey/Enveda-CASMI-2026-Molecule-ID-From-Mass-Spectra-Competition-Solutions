"""ms-pred export on synthetic tables: selection invariants, .ms text through the SIRIUS reader behaviour, panel export."""
import ast
import os
import subprocess
from itertools import groupby

import numpy as np
import pandas as pd
import pytest
from fmadapt import export

MSPRED_PYTHON = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))), 'data', 'fm-adapt', 'ms-pred', '.venv', 'bin', 'python')


def parse_sirius(lines):
    """Our restatement of ms-pred parse_spectra's grouping (misc_utils.py:1899-1963): runs of '>'/'#' lines are
    headers; the first run is metadata ('>key value'), each later run's first line names the peak block after it."""
    lines = [x.strip() for x in lines]
    it = groupby(lines, lambda x: x.startswith(('>', '#')))
    meta, blocks = {}, {}
    for n, (_, header) in enumerate(it):
        header = list(header)
        body = list(next(it)[1])
        if n == 0:
            for x in header:
                if ' ' in x:
                    k, v = x.split(' ', 1)
                    meta[k[1:]] = v
        else:
            peaks = [[float(v) for v in p.split()[:2]] for p in body if p.strip()]
            if peaks:
                blocks[header[0].split('>')[1]] = np.array(peaks)
    return meta, blocks


def synthetic_rows():
    """Groups 0-9: H_B {0}, H_A {1}, VAL {2, 3}; tims rows (instr 0) and other rows (instr 1) of several ce."""
    recs = []
    for g in range(10):
        for j in range(6):
            recs.append({'group': g, 'ikey': f'K{g:02d}', 'ingest_lib': 'enveda-180' if j < 4 else 'mona',
                         'adduct': '[M+H]+' if j % 2 == 0 else '[M-H]-', 'mode': 1 if j % 2 == 0 else 0,
                         'instr': 0 if j < 4 else 1, 'ce': 10.0 * (j + 1), 'precursor_mz': 200.0 + g, 'keep': True})
        # duplicate of row j=0 up to ce rounding (10.4 -> 10): must be deduped away
        recs.append(dict(recs[-6], ce=10.4))
    recs.append({'group': 9, 'ikey': 'K09', 'ingest_lib': 'mona', 'adduct': '[M+2H]2+', 'mode': 1, 'instr': 1,
                 'ce': 30.0, 'precursor_mz': 105.0, 'keep': True})
    recs.append({'group': 9, 'ikey': 'K09', 'ingest_lib': 'mona', 'adduct': '[M+H]+', 'mode': 1, 'instr': 1,
                 'ce': float('nan'), 'precursor_mz': 209.0, 'keep': True})
    rows = pd.DataFrame(recs)
    rows.insert(0, 'row_index', np.arange(len(rows), dtype=np.int64))
    return rows


SPLIT = {'H_B': frozenset({0}), 'H_A': frozenset({1}), 'VAL': frozenset({2, 3})}


def run_select(params, nist=()):
    rows = synthetic_rows()
    n_peaks = np.full(len(rows), 10)
    n_peaks[47] = 2                                # group 6, other stratum, negative mode
    group = rows['group'].to_numpy()
    h_a_tims = (group == 1) & (rows['instr'].to_numpy() == 0)
    train_rows = rows['row_index'].to_numpy()[~np.isin(group, [0, 2, 3]) & ~h_a_tims]
    known = frozenset(rows['ikey'])
    coconut = frozenset({'K04', 'K05'})
    out, report = export.select(rows, n_peaks, SPLIT, train_rows, np.array(nist, dtype=np.int64), known, coconut,
                                params)
    return rows, out, report


def test_selection_excludes_held_out_nist_and_ineligible_rows():
    _, out, _ = run_select(export.SelectParams(), nist=[30, 31])
    assert not set(out['group']) & {0, 1}
    assert not set(out['row_index']) & {30, 31, 47}
    assert out['adduct'].isin(list(export.ADDUCT_TO_MSP)).all()
    assert np.isfinite(out['ce']).all()
    key = list(zip(out['group'], out['adduct'], export.round_ce(out['ce']), out['instr']))
    assert len(key) == len(set(key))


def test_val_test_only_from_val_groups_disjoint_and_capped():
    _, out, _ = run_select(export.SelectParams(val_n=7, test_n=7))
    vt = out[out['split'] != 'train']
    assert set(vt['group']) <= {2, 3}
    assert not set(out.loc[out['split'] == 'train', 'group']) & {2, 3}
    assert (vt['split'] == 'test').sum() <= 7 and (vt['split'] == 'val').sum() <= 7
    assert not set(vt.loc[vt['split'] == 'val', 'group']) & set(vt.loc[vt['split'] == 'test', 'group'])
    assert out['row_index'].is_unique


def test_tims_stratum_cap_spreads_rows_over_groups():
    # training groups 4-9 hold 4 distinct tims rows each (the ce-10.4 duplicate is deduped); cap 12 -> 2 per group
    _, out, _ = run_select(export.SelectParams(tims_n=12, per_group=2))
    tims = out[(out['split'] == 'train') & (out['stratum'] == 'tims')]
    assert len(tims) == 12
    assert tims.groupby('group').size().max() == 2
    assert (tims['instr'] == 0).all()


def test_other_stratum_coconut_first_with_negative_quota():
    _, out, _ = run_select(export.SelectParams(other_n=4, neg_frac=0.5))
    other = out[(out['split'] == 'train') & (out['stratum'] == 'other')]
    assert len(other) == 4
    assert set(other['ikey']) == {'K04', 'K05'}
    assert (other['mode'] == 0).sum() >= 2


def test_selection_is_seeded():
    a = run_select(export.SelectParams(tims_n=9, seed=3))[1]
    b = run_select(export.SelectParams(tims_n=9, seed=3))[1]
    pd.testing.assert_frame_equal(a, b)


def test_subsample_covers_splits_strata_and_modes():
    _, out, _ = run_select(export.SelectParams(test_n=6))
    s = export.subsample(out, 20, seed=1)
    assert len(s) <= 20 and set(s['row_index']) <= set(out['row_index'])
    train = s[s['split'] == 'train']
    assert set(train['stratum']) == {'tims', 'other'} and set(train['mode']) == {0, 1}
    assert {'val', 'test'} <= set(s['split'])


def test_labels_frame_maps_adduct_instrument_and_ce():
    _, out, _ = run_select(export.SelectParams())
    struct = pd.DataFrame({'ikey': [f'K{g:02d}' for g in range(10)], 'smiles': [f'C{"C" * g}' for g in range(10)],
                           'formula': [f'C{g + 1}' for g in range(10)]}).set_index('ikey')
    labels = export.labels_frame(out, struct)
    assert list(labels.columns) == export.LABEL_COLUMNS
    first = out.iloc[0]
    row = labels.iloc[0]
    assert row['spec'] == f"r{first['row_index']}"
    assert row['instrument'] == ('QTOF' if first['instr'] in (0, 2) else 'Orbitrap')
    assert ast.literal_eval(row['collision_energies']) == [str(int(export.round_ce(first['ce'])))]
    assert row['smiles'] == struct.loc[first['ikey'], 'smiles']


def test_ms_text_round_trips_through_sirius_reader():
    mz = np.array([50.12345, 101.5, 180.0001], dtype=np.float32)
    it = np.array([0.25, 1.0, 0.0039], dtype=np.float16)
    text = export.ms_text('r7', 'C9H10O2', 151.075, '[M+CHO2]-', 'ABCDEFGHIJKLMN', 'QTOF', 39.6, mz, it)
    meta, blocks = parse_sirius(text.split('\n'))
    assert meta == {'compound': 'r7', 'formula': 'C9H10O2', 'parentmass': '151.075000', 'ionization': '[M+CHO2]-',
                    'InChIKey': 'ABCDEFGHIJKLMN', 'instrumentation': 'QTOF'}
    assert list(blocks) == ['collision 40']
    assert np.allclose(blocks['collision 40'][:, 0], mz, atol=1e-4)
    assert np.allclose(blocks['collision 40'][:, 1], it.astype(np.float64), rtol=1e-5)


def test_ms_text_without_blank_line_would_lose_the_peaks():
    text = export.ms_text('r7', 'C2', 50.0, '[M+H]+', 'K', 'QTOF', 20, [10.0, 20.0], [1.0, 0.5])
    assert '\n\n>collision 20\n' in text
    _, blocks = parse_sirius(text.replace('\n\n', '\n').split('\n'))
    assert blocks == {}


def _mspred_common_importable():
    if not os.path.exists(MSPRED_PYTHON):
        return False
    probe = subprocess.run([MSPRED_PYTHON, '-c', 'import ms_pred.common'], capture_output=True, check=False)
    return probe.returncode == 0


@pytest.mark.skipif(not _mspred_common_importable(), reason='ms-pred env without importable ms_pred.common')
def test_spec_files_read_by_mspred(tmp_path):
    path = str(tmp_path / 'spec_files.hdf5')
    text = export.ms_text('r3', 'C9H10O2', 151.075, '[M+H]+', 'K', 'Orbitrap', 35.0, [50.0, 99.5], [0.3, 1.0])
    assert export.write_spec_files(path, [('r3.ms', text)], MSPRED_PYTHON) == 1
    code = ('import sys, ms_pred.common as c; h = c.HDF5Dataset(sys.argv[1]); '
            'm, s = c.parse_spectra(h.read_str("r3.ms").split("\\n")); '
            'print(m["parentmass"], m["ionization"], list(s.keys()), len(s["35"].spec))')
    out = subprocess.run([MSPRED_PYTHON, '-c', code, path], capture_output=True, text=True, check=True).stdout
    assert out.split() == ['151.075000', '[M+H]+', "['35']", '2']


def panel_inputs():
    queries = pd.DataFrame({'query_id': ['p:1', 'p:2', 'p:3'], 'truth_ikey': ['T1', 'T2', 'T3'],
                            'formula': ['C1', 'C2', 'C3'], 'row_indices': [[0, 1], [2], [3]]})
    candidates = pd.DataFrame({'query_id': ['p:1', 'p:1', 'p:2', 'p:2', 'p:3'], 'order': [0, 1, 0, 1, 0],
                               'cand_ikey': ['T1', 'X1', 'T2', 'X2', 'T3'], 'pool_row': [0, 1, 2, 3, 4],
                               'is_truth': [True, False, True, False, True]})
    rows = pd.DataFrame({'row_index': [0, 1, 2, 3], 'mode': [0, 1, 1, 1],
                         'adduct': ['[M+CH2O2-H]-', '[M+2H]2+', '[M-2H2O+H]+', '[M+H]+'],
                         'instr': [0, 1, 2, 3], 'ce': [39.6, np.nan, 20.0, 30.0],
                         'precursor_mz': [101.0, 102.0, 103.0, 104.0]}).set_index('row_index')
    pool = pd.DataFrame({'smiles': ['S0', 'S1', 'S2', 'S3', 'S4'], 'formula': ['C1', 'C1', 'C2', 'C2', 'C3']})
    store = {i: (np.array([50.0 + i], np.float32), np.array([1.0], np.float16)) for i in range(4)}

    class Store:
        def get(self, i):
            return store[i]

    return queries, candidates, rows, Store(), pool


def test_panel_export_maps_adducts_and_keeps_truth_once():
    q, c, rows, store, pool = panel_inputs()
    qt, ct, report = export.panel_frames(q, c, rows, store, pool, nist_rows=[3])
    qd, cd = qt.to_pandas(), ct.to_pandas()
    assert qt.schema.equals(export.PANEL_QUERY_SCHEMA) and ct.schema.equals(export.PANEL_CANDIDATE_SCHEMA)
    assert set(qd['query_id']) == {'p:1', 'p:2'} and report['nist14_queries_dropped'] == 1
    assert qt.column('msp_adduct').to_pylist() == ['[M+CHO2]-', None, '[M-H4O2+H]+']
    assert qd.set_index('row_index')['instrument'].to_dict() == {0: 'QTOF', 1: 'Orbitrap', 2: 'QTOF'}
    assert qd.loc[qd['row_index'] == 0, 'ce'].item() == 40.0 and np.isnan(qd.loc[qd['row_index'] == 1, 'ce'].item())
    assert (qd['spec'] == 'r' + qd['row_index'].astype(str)).all()
    assert cd.groupby('query_id')['is_truth'].sum().eq(1).all()
    truth = cd[cd['is_truth']].set_index('query_id')['cand_ikey']
    assert truth.to_dict() == qd.drop_duplicates('query_id').set_index('query_id')['truth_ikey'].to_dict()
    assert cd['smiles'].tolist() == ['S0', 'S1', 'S2', 'S3']


def test_panel_subsample_is_seeded_and_sized():
    q, c, rows, store, pool = panel_inputs()
    a = export.panel_frames(q, c, rows, store, pool, [], n=2, seed=0)[0].to_pandas()
    b = export.panel_frames(q, c, rows, store, pool, [], n=2, seed=0)[0].to_pandas()
    assert a['query_id'].nunique() == 2
    pd.testing.assert_frame_equal(a, b)
