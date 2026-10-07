"""Behavioural tests of the split builder/checker and the isomer panels on synthetic tables."""
import json

import build_panels
import build_splits
import numpy as np
import pandas as pd
import pytest
from isoranker import panels, splits
from isoranker.splits import h

FILLER = range(10, 210)


def _rows_spec():
    """(group, ikey, lib, keep, instr, mode, n_peaks) per train row."""
    spec = [(0, 'K0', 'enveda-np-examples', False, 0, 1, 5)] * 2       # np-examples group, all dropped
    spec += [(1, 'K1', 'gnps', True, 1, 1, 5)] * 20                     # holdout (alias = ikey), gnps orbitrap
    spec += [(1, 'K1', 'gnps', True, 2, 0, 5)] * 3                      # same lib, other instrument
    spec += [(1, 'K1', 'riken', True, 1, 1, 5)] * 2                     # other lib
    spec += [(1, 'K1', 'gnps', True, 1, 1, 1)]                          # too few peaks
    spec += [(2, 'K2', 'riken', True, 2, 0, 5)] * 2                     # holdout (alias = inchikey14)
    spec += [(3, 'K3', 'enveda-180', True, 0, 1, 5)] * 2                # H_A eligible
    spec += [(3, 'K3', 'gnps', True, 1, 1, 5)] * 2
    spec += [(4, 'K4', 'enveda-180', True, 0, 1, 5)] * 2                # no non-timsTOF row: never H_A
    spec += [(5, 'K5', 'enveda-np-examples', True, 0, 1, 5)] * 3        # np_b query
    spec += [(5, 'K5', 'gnps', True, 1, 1, 5)]
    spec += [(g, f'F{g}', 'gnps', True, 1, 1, 5) for g in FILLER]
    return spec


def _structures():
    recs = [('S0', 'K0', 0, 'C1'), ('S1', 'K1', 1, 'C1'), ('S2', 'K2', 2, 'C1'), ('S2B', 'K2B', 2, 'C1'),
            ('S3', 'K3', 3, 'C3'), ('S4', 'K4', 4, 'C4'), ('S5', 'K5', 5, 'C5')]
    recs += [(f'SF{g}', f'F{g}', g, 'C1') for g in FILLER]
    return pd.DataFrame(recs, columns=['inchikey14', 'ikey', 'group', 'formula']).assign(
        group=lambda d: d['group'].astype('int32'))


def _make(tmp_path, pool_extra=()):
    spec = _rows_spec()
    rows = pd.DataFrame(spec, columns=['group', 'ikey', 'ingest_lib', 'keep', 'instr', 'mode', 'n'])
    rows.insert(0, 'row_index', np.arange(len(rows), dtype=np.int64))
    (tmp_path / 'peaks').mkdir()
    np.save(tmp_path / 'peaks' / 'offsets.npy', np.concatenate([[0], np.cumsum(rows.pop('n'))]).astype(np.int64))
    rows = rows.astype({'group': 'int32', 'instr': 'int8', 'mode': 'int8'})
    rows.to_parquet(tmp_path / 'rows.parquet')
    _structures().to_parquet(tmp_path / 'structures.parquet')
    q1 = int(rows.index[(rows['group'] == 1) & (rows['instr'] == 1)][0])
    holdout = [
        {'group': 'K1', 'identity_aliases': ['K1'], 'query': {'row_index': q1, 'source': 'gnps'}},
        {'group': 'S2', 'identity_aliases': ['S2'], 'query': {'row_index': int(rows.index[rows['group'] == 2][0]),
                                                              'source': 'riken'}},
        {'group': 'ZZ', 'identity_aliases': ['NOPE'], 'query': {'row_index': 0, 'source': 'gnps'}},
    ]
    validation = tmp_path / 'validation.json'
    validation.write_text(json.dumps({'structure_holdout': holdout}))
    pool = [('K1', 'C1'), ('K2', 'C1'), ('K2B', 'C1'), ('K3', 'C3'), ('X3', 'C3'), ('K5', 'C5')]
    pool += [(f'X{i:03d}', 'C1') for i in range(150)] + list(pool_extra)
    pool = pd.DataFrame(pool, columns=['ikey', 'formula']).sort_values(['formula', 'ikey']).reset_index(drop=True)
    pool['in_train'] = pool['ikey'].str.startswith('K')
    (tmp_path / 'pool').mkdir()
    pool.to_parquet(tmp_path / 'pool' / 'pool.parquet')
    return rows, str(validation)


@pytest.fixture
def built(tmp_path):
    rows, validation = _make(tmp_path)
    assert build_splits.main(['--out', str(tmp_path), '--validation', validation]) == 0
    return tmp_path, rows, validation


def test_split_sets(built):
    out, _, _ = built
    split = splits.load_split(out / 'split.json')
    assert split['H_B'] == {0, 1, 2, 5}
    assert split['H_A'] == {3}
    assert split['VAL'] == {g for g in FILLER if h('V', g) % 100 < 2}
    assert {'K0', 'K1', 'K2', 'K2B', 'K5'} <= split['neg_exclude_ikeys']
    assert split['counts']['holdout_unmapped'] == 1
    pool = pd.read_parquet(out / 'pool' / 'pool.parquet')
    assert not set(pool.loc[splits.negative_mask(pool, split), 'ikey']) & {'K1', 'K2', 'K2B', 'K5'}


def test_training_mask(built):
    out, rows, _ = built
    split = splits.load_split(out / 'split.json')
    train = set(np.load(out / 'train_rows.npy').tolist())
    held = rows['group'].isin(split['H_B'] | split['VAL'])
    assert not train & set(rows.index[held])
    g3 = rows[rows['group'] == 3]
    assert set(g3.index[g3['ingest_lib'] == 'gnps']) <= train
    assert not set(g3.index[g3['ingest_lib'] == 'enveda-180']) & train
    assert set(rows.index[rows['group'] == 4]) <= train


def test_check_passes_then_fails_on_corruption(built):
    out, rows, _ = built
    assert build_splits.main(['--out', str(out), '--check']) == 0
    train = np.load(out / 'train_rows.npy')
    np.save(out / 'train_rows.npy', np.sort(np.append(train, rows.index[rows['group'] == 1][0])))
    assert build_splits.main(['--out', str(out), '--check']) != 0


def test_panels(built):
    out, rows, validation = built
    assert build_panels.main(['--out', str(out), '--validation', validation]) == 0
    q, c = panels.load_panel(out, 'holdout_b')
    assert sorted(q['query_id']) == ['holdout_b:1', 'holdout_b:2']
    q1 = q.set_index('query_id').loc['holdout_b:1']
    idx = list(q1['row_indices'])
    assert len(idx) == 16 and idx == sorted(idx)
    assert set(rows.loc[idx, 'ingest_lib']) == {'gnps'} and set(rows.loc[idx, 'instr']) == {1}
    for qid, cand in c.groupby('query_id'):
        assert cand['cand_ikey'].is_unique and len(cand) <= 100
        assert cand['is_truth'].sum() == 1 and cand.sort_values('order').iloc[0]['is_truth']
    c2 = c[c['query_id'] == 'holdout_b:2']
    assert c2.iloc[0]['cand_ikey'] == 'K2' and 'K2B' not in set(c2['cand_ikey'])
    pool = pd.read_parquet(out / 'pool' / 'pool.parquet')
    assert set(pool.loc[c['pool_row'], 'formula']) == {'C1'}
    assert (pool.loc[c['pool_row'], 'ikey'].to_numpy() == c['cand_ikey'].to_numpy()).all()
    assert q1['n_candidates'] == 100 and q1['n_same_formula'] == 152
    xq, xc = panels.load_panel(out, 'xinst_a')
    assert list(xq['query_id']) == ['xinst_a:3'] and list(xc['cand_ikey']) == ['K3', 'X3']
    assert list(xc['in_train']) == [True, False] and list(xc['train_pos']) == [True, False]
    assert (c['in_train'] == c['cand_ikey'].str.startswith('K')).all() and not c['train_pos'].any()
    manifest = json.loads((out / 'panels' / 'manifest.json').read_text())
    assert manifest['panels']['np_b']['skips'] == {'single_candidate': 1}
    assert manifest['panels']['holdout_b']['skips'] == {'no_rows': 1}
    first = {k: v['sha256'] for k, v in manifest['panels'].items()}
    assert build_panels.main(['--out', str(out), '--validation', validation]) == 0
    again = json.loads((out / 'panels' / 'manifest.json').read_text())
    assert {k: v['sha256'] for k, v in again['panels'].items()} == first


def test_training_positive_ikeys(built):
    out, _, _ = built
    split = splits.load_split(out / 'split.json')
    assert panels.training_positive_ikeys(out) == {'K3', 'K4'} | {f'F{g}' for g in FILLER if g not in split['VAL']}


def test_swap_partners_derangement_within_modes():
    ids = [f'q{i:02d}' for i in range(9)]
    modes = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1])
    p = panels.swap_partners(ids, modes, 'val')
    assert (p != np.arange(9)).all() and sorted(p.tolist()) == list(range(9))
    assert (modes[p] == modes).all()
    assert np.array_equal(p, panels.swap_partners(ids, modes, 'val'))
    order = np.array([3, 0, 8, 5, 1, 7, 2, 6, 4])  # same queries, shuffled: same pairing by query_id
    q = panels.swap_partners([ids[i] for i in order], modes[order], 'val')
    assert [order[j] for j in q] == [p[i] for i in order]


def test_swap_partners_singleton_fallback():
    p = panels.swap_partners(['a', 'b', 'c', 'd'], [1, 1, 1, 0], 'np_b')
    assert (p[:3] != np.arange(3)).all() and sorted(p[:3].tolist()) == [0, 1, 2]
    assert p[3] in (0, 1, 2)
    assert panels.swap_partners(['a', 'b'], [1, 0], 'np_b').tolist() == [1, 0]
    with pytest.raises(ValueError):
        panels.swap_partners(['a'], [1], 'np_b')


def test_truth_not_in_pool(built):
    out, rows, _ = built
    split = splits.load_split(out / 'split.json')
    pool = panels.Pool(pd.DataFrame({'ikey': ['X3'], 'formula': ['C3'], 'in_train': [False]}))
    q, c, skips = panels.build_panel('xinst_a', rows, splits.peak_counts(out), split, pool, _structures(), frozenset())
    assert q.empty and c.empty and skips['truth_not_in_pool'] == 1
