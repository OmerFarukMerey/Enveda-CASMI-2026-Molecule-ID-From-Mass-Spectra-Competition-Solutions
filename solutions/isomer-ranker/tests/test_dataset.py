"""Behavioural tests of training instances, hard negatives, batching, raw spectra, and a tiny train + score_panels run."""
import json
from types import SimpleNamespace

import build_neighbors
import numpy as np
import pandas as pd
import pytest
import score_panels
import torch
import train
from isoranker import dataset, panels, spectra
from isoranker.constants import ADDUCT_INDEX, FP_BITS, FP_BYTES

# Pool: formula C10H (K00..K39), C11H (K40..K42), C12H (K43..K79); COCONUT structures = K44 and up.
POOL = [(f'K{i:02d}', 'C10H' if i < 40 else 'C11H' if i < 43 else 'C12H') for i in range(80)]
NEG_EXCLUDE = ['K02', 'K03', 'K42']
# (group, ikey, lib, instr, n_rows)
ROWS = [
    (0, 'K00', 'gnps', 1, 3), (0, 'K01', 'gnps', 1, 1), (0, 'K01', 'riken', 2, 2),
    (1, 'K40', 'gnps', 1, 5),
    (2, 'KZZ', 'gnps', 1, 2),
    (3, 'K43', 'gnps', 1, 2), (3, 'K43', 'enveda-180', 0, 2),
    *[(g, f'K{g + 40}', 'gnps', 1, 2) for g in range(4, 10)],
    (10, 'K02', 'gnps', 1, 3),
    (11, 'K03', 'enveda-np-examples', 0, 3),
]
SPLIT = {'seed': 2026, 'H_B': [11], 'H_A': [3], 'VAL': [10], 'neg_exclude_ikeys': NEG_EXCLUDE}


def make_data(root):
    """Tiny data dir: rows.parquet, peaks/, pool/, split.json, train_rows.npy and the four panels."""
    rng = np.random.default_rng(0)
    recs = [(g, k, lib, instr) for g, k, lib, instr, n in ROWS for _ in range(n)]
    rows = pd.DataFrame(recs, columns=['group', 'ikey', 'ingest_lib', 'instr'])
    n = len(rows)
    rows.insert(0, 'row_index', np.arange(n, dtype=np.int64))
    rows['adduct_idx'] = rng.integers(0, 10, n).astype(np.int8)
    rows['mode'] = (rows['adduct_idx'] < 6).astype(np.int8)
    rows['ce'] = np.where(np.arange(n) % 3 == 0, np.nan, 30.0).astype(np.float32)
    rows['ce_n'] = np.where(np.arange(n) % 3 == 0, 0, 1).astype(np.int8)
    rows['precursor_mz'] = rng.uniform(200, 400, n)
    rows = rows.astype({'group': 'int32', 'instr': 'int8'})
    rows.to_parquet(root / 'rows.parquet')
    chunks = []
    for prec in rows['precursor_mz']:
        k = int(rng.integers(3, 20))
        mz, it = spectra.preprocess(rng.uniform(50, prec, k), rng.uniform(1, 100, k), prec)
        chunks.append((mz, it, [len(mz)]))
    spectra.write_store(root / 'peaks', chunks)
    (root / 'pool').mkdir()
    pd.DataFrame({'ikey': [k for k, _ in POOL], 'smiles': 'C', 'formula': [f for _, f in POOL], 'exact_mass': 100.0,
                  'coconut': [k >= 'K44' for k, _ in POOL]}).to_parquet(root / 'pool' / 'pool.parquet')
    np.save(root / 'pool' / 'fp.npy', rng.integers(0, 256, (len(POOL), FP_BYTES), dtype=np.uint8))
    (root / 'split.json').write_text(json.dumps(SPLIT))
    train_rows = rows.index[~rows['group'].isin([10, 11]) & ~((rows['group'] == 3)
                                                              & (rows['ingest_lib'] == 'enveda-180'))]
    np.save(root / 'train_rows.npy', train_rows.to_numpy(dtype=np.int64))
    row_of = {k: i for i, (k, _) in enumerate(POOL)}
    train_pos = panels.training_positive_ikeys(root)
    second = (2, 'gnps', 'K04', ['K00', 'K01', 'K05'], 0)  # every panel also gets a mode-0 query on group 2's rows
    for name, first in (('val', (10, 'gnps', 'K02', ['K10', 'K11', 'K12', 'K13'], 1)),
                        ('np_b', (11, 'enveda-np-examples', 'K03', [f'K{i}' for i in range(14, 30)], 1)),
                        ('holdout_b', (11, 'enveda-np-examples', 'K03', ['K30', 'K31'], 1)),
                        ('xinst_a', (3, 'enveda-180', 'K43', [f'K{i}' for i in range(50, 80)], 1))):
        qs, cs = [], []
        for group, lib, truth, others, mode in (first, second):
            idx = rows.index[(rows['group'] == group) & (rows['ingest_lib'] == lib)].tolist()
            qid = f'{name}:{group}'
            cands = [truth] + others
            qs.append({'query_id': qid, 'panel': name, 'group': group, 'truth_ikey': truth, 'formula': 'C10H',
                       'n_same_formula': len(others), 'n_candidates': len(cands), 'n_spectra': len(idx),
                       'ingest_lib': lib, 'mode': mode, 'row_indices': idx})
            cs.append(pd.DataFrame({'query_id': qid, 'order': np.arange(len(cands)), 'cand_ikey': cands,
                                    'pool_row': [row_of[k] for k in cands], 'is_truth': [k == truth for k in cands],
                                    'in_train': [k in train_pos or k < 'K20' for k in cands],
                                    'train_pos': [k in train_pos for k in cands]}))
        panels.write_panel(root, name, pd.DataFrame(qs), pd.concat(cs, ignore_index=True))
    return rows


@pytest.fixture
def data_dir(tmp_path):
    make_data(tmp_path)
    return tmp_path


def _instance(data, key):
    return next(i for i, inst in enumerate(data.instances) if inst[0] == key)


def test_instances_grouped_with_majority_positive(data_dir):
    data = dataset.TrainData(data_dir, k_neg=5)
    keys = [inst[0] for inst in data.instances]
    assert keys == sorted(keys)
    by_key = {inst[0]: inst for inst in data.instances}
    assert by_key[(0, 'gnps', 1)][2] == 'K00'
    assert len(by_key[(0, 'gnps', 1)][1]) == 4
    assert by_key[(0, 'riken', 2)][2] == 'K01'
    assert (3, 'enveda-180', 0) not in by_key and (10, 'gnps', 1) not in by_key
    assert data.counts['dropped_not_in_pool'] == 1
    assert len(data) == data.counts['instances'] == 10
    limited = dataset.TrainData(data_dir, k_neg=5, limit_instances=3)
    assert len(limited) == 3 and {i[0] for i in limited.instances} <= set(keys)


def test_hard_negatives_same_formula_and_excluded(data_dir):
    data = dataset.TrainData(data_dir, k_neg=31, neg_source='all')
    pool = pd.read_parquet(data_dir / 'pool' / 'pool.parquet')
    ikeys, formulas = pool['ikey'].to_numpy(), pool['formula'].to_numpy()
    i = _instance(data, (0, 'gnps', 1))
    for epoch in range(3):
        data.set_epoch(epoch)
        s = data[i]
        neg = s['neg_rows']
        assert len(set(neg.tolist())) == 31 and s['hard'].all()
        assert set(formulas[neg]) == {'C10H'}
        assert not set(ikeys[neg]) & {'K00', 'K01', *NEG_EXCLUDE}


def test_negatives_filled_when_formula_is_small(data_dir):
    data = dataset.TrainData(data_dir, k_neg=10, neg_source='all')
    pool = pd.read_parquet(data_dir / 'pool' / 'pool.parquet')
    ikeys = pool['ikey'].to_numpy()
    s = data[_instance(data, (1, 'gnps', 1))]
    neg, hard = s['neg_rows'], s['hard']
    assert s['pos_ikey'] == 'K40'
    assert len(set(neg.tolist())) == 10
    assert ikeys[neg[hard]].tolist() == ['K41']
    assert not set(ikeys[neg]) & {'K40', *NEG_EXCLUDE}


def test_neg_source_positives_draws_only_training_positives(data_dir):
    pool = pd.read_parquet(data_dir / 'pool' / 'pool.parquet')
    ikeys = pool['ikey'].to_numpy()
    allowed = panels.training_positive_ikeys(data_dir)
    assert allowed == {'K00', 'K01', 'K40', 'KZZ', *(f'K{g + 40}' for g in range(3, 10))}
    drawn = {}
    for source in dataset.NEG_SOURCES:
        data = dataset.TrainData(data_dir, k_neg=5, neg_source=source)
        drawn[source] = set()
        for epoch in range(5):
            data.set_epoch(epoch)
            drawn[source] |= {k for i in range(len(data)) for k in ikeys[data[i]['neg_rows']]}
    assert dataset.TrainData(data_dir, k_neg=5).n_eligible == 10
    assert drawn['positives'] <= allowed and drawn['positives']
    assert drawn['all'] - allowed
    with pytest.raises(ValueError):
        dataset.TrainData(data_dir, k_neg=5, neg_source='coconut')


def test_subset_sizes_and_determinism(data_dir):
    data = dataset.TrainData(data_dir, max_spectra=3, k_neg=5)
    i = _instance(data, (0, 'gnps', 1))
    sizes = set()
    for epoch in range(30):
        data.set_epoch(epoch)
        sizes.add(len(data[i]['spectra']))
    assert sizes == {1, 2, 3}
    data.set_epoch(4)
    a, b = data[i], data[i]
    assert np.array_equal(a['neg_rows'], b['neg_rows']) and len(a['spectra']) == len(b['spectra'])


def _write_neighbors(root, lists, m=8):
    table = np.full((len(POOL), m), -1, dtype=np.int32)
    for row, nb in lists.items():
        table[row, :len(nb)] = nb
    np.save(root / 'pool' / 'neighbors.npy', table)


def test_similar_negatives_come_first_from_the_filtered_neighbor_list(data_dir):
    # K00's list: K01 (same group), K02 (H_B/VAL structure), K00 (itself), then K05..K08 (usable).
    _write_neighbors(data_dir, {0: [1, 2, 0, 5, 6, 7, 8]})
    data = dataset.TrainData(data_dir, k_neg=10, neg_source='all', neg_strategy='similar', similar_frac=0.5)
    assert data.n_similar == 5
    i = _instance(data, (0, 'gnps', 1))
    for epoch in range(5):
        data.set_epoch(epoch)
        s = data[i]
        neg, hard, similar = s['neg_rows'], s['hard'], s['similar']
        assert set(neg[:4].tolist()) == {5, 6, 7, 8} and similar.tolist() == [True] * 4 + [False] * 6
        assert len(set(neg.tolist())) == 10 and hard.all()   # the short list is topped up from the same formula
        assert not set(neg.tolist()) & {0, 1, 2, 3}


def test_similar_draw_size_and_fill_beyond_the_formula(data_dir):
    # K43 (formula C12H, positives-only eligible: K43..K49) lists K50 (not a training positive) and K44..K49.
    _write_neighbors(data_dir, {43: [50, 44, 45, 46, 47, 48, 49]})
    data = dataset.TrainData(data_dir, k_neg=7, neg_strategy='similar', similar_frac=0.3)
    i = _instance(data, (3, 'gnps', 1))
    seen = set()
    for epoch in range(10):
        data.set_epoch(epoch)
        neg, hard, similar = (data[i][k] for k in ('neg_rows', 'hard', 'similar'))
        assert similar.sum() == 2 and similar[:2].all() and set(neg[:2].tolist()) <= set(range(44, 50))
        assert hard.sum() == 6 and set(neg[:6].tolist()) == set(range(44, 50)) and not hard[6:].any()
        assert 50 not in neg and 43 not in neg and len(set(neg.tolist())) == 7
        seen |= set(neg[:2].tolist())
    assert len(seen) > 2   # uniform over the list, not its head


def test_similar_needs_the_neighbor_table(data_dir):
    with pytest.raises(FileNotFoundError, match='build_neighbors'):
        dataset.TrainData(data_dir, k_neg=5, neg_strategy='similar')


def test_coconut_weighted_sampler_rate_and_determinism(data_dir):
    data = dataset.TrainData(data_dir, k_neg=5, np_weight=3.0)
    coconut = data.pos_coconut
    assert 0 < coconut.sum() < len(data)
    assert np.array_equal(data.instance_weights(), np.where(coconut, 3.0, 1.0))
    assert (dataset.TrainData(data_dir, k_neg=5).instance_weights() == 1.0).all()
    args = SimpleNamespace(seed=7, batch=4, workers=0, np_weight=3.0)
    draws = np.zeros(len(data))
    for epoch in range(400):
        np.add.at(draws, list(train.epoch_loader(data, epoch, args).sampler), 1)
    ratio = draws[coconut].mean() / draws[~coconut].mean()
    assert ratio == pytest.approx(3.0, rel=0.15)
    same = [list(train.epoch_loader(data, 5, args).sampler) for _ in range(2)]
    assert same[0] == same[1] != list(train.epoch_loader(data, 6, args).sampler)


def test_collate_shapes_and_masks(data_dir):
    data = dataset.TrainData(data_dir, max_spectra=4, k_neg=5)
    samples = [data[i] for i in range(4)]
    batch = data.collate(samples)
    s_max = max(len(s['spectra']) for s in samples)
    p_max = max(len(sp[0]) for s in samples for sp in s['spectra'])
    assert batch['mz'].shape == (4, s_max, p_max) and batch['peak_mask'].shape == (4, s_max, p_max)
    assert batch['spec_mask'].sum(1).tolist() == [len(s['spectra']) for s in samples]
    for b, s in enumerate(samples):
        for j, sp in enumerate(s['spectra']):
            assert batch['peak_mask'][b, j].sum() == len(sp[0])
            assert torch.equal(batch['mz'][b, j, :len(sp[0])], torch.tensor(np.array(sp[0])))
            assert batch['ce_missing'][b, j] == float(np.isnan(sp[6]))
    assert batch['pos_fp'].shape == (4, FP_BITS) and batch['neg_fp'].shape == (4, 5, FP_BITS)
    packed = np.load(data_dir / 'pool' / 'fp.npy')
    expected = np.unpackbits(packed[[s['pos_row'] for s in samples]], axis=1)[:, :FP_BITS]
    assert torch.equal(batch['pos_fp'], torch.from_numpy(expected.astype(np.float32)))
    assert batch['pos_ikey'] == [s['pos_ikey'] for s in samples]
    assert batch['similar'].shape == (4, 5) and not batch['similar'].any()
    assert batch['pos_coconut'].tolist() == [s['pos_coconut'] for s in samples]


def test_spectra_from_raw_matches_preprocess():
    rec = {'mz': [50.0, 120.0, 400.0, 180.0], 'it': [10.0, 100.0, 50.0, 0.1], 'precursor_mz': 200.0,
           'adduct': '[M+Na]+', 'ionization_mode': 'positive', 'instrument_type': 'timsTOF Pro',
           'collision_energy_ev': [20.0, 40.0]}
    out = dataset.spectra_from_raw([rec, {**rec, 'adduct': '[M+2H]2+'}, {**rec, 'collision_energy_ev': None,
                                                                         'ionization_mode': 'negative'}])
    assert len(out) == 2
    mz, it = spectra.preprocess(rec['mz'], rec['it'], rec['precursor_mz'])
    assert np.array_equal(out[0][0], mz) and np.array_equal(out[0][1], it)
    assert out[0][2:] == (200.0, ADDUCT_INDEX['[M+Na]+'], 1, 0, 30.0, 2)
    assert out[1][4] == 0 and np.isnan(out[1][6]) and out[1][7] == 0


def test_train_and_score_panels_smoke(data_dir, tmp_path):
    run = tmp_path / 'run'
    args = ['--data', str(data_dir), '--run', str(run), '--max-epochs', '1', '--eval-every', '5', '--device', 'cpu',
            '--workers', '0', '--batch', '4', '--k-neg', '5', '--warmup', '2', '--d', '32', '--layers', '1',
            '--heads', '4', '--ff', '64', '--emb', '16']
    assert train.main(args) == 0
    assert (run / 'best.pt').exists() and (run / 'last.pt').exists()
    lines = [json.loads(x) for x in (run / 'metrics.jsonl').read_text().splitlines()]
    assert lines and all(0.0 <= x['val_mrr'] <= 1.0 for x in lines)
    for x in lines:
        assert x['val_gain'] == pytest.approx(x['val_mrr'] - x['val_mrr_swap'])
        assert 0.0 <= x['val_mrr_matched'] <= 1.0
    summary = json.loads((run / 'summary.json').read_text())
    best = max(lines, key=lambda x: x['val_gain'])
    assert summary['steps'] == 2 and summary['select'] == 'val_gain' and summary['best_step'] == best['step']
    assert summary['best_val_gain'] == best['val_gain'] and summary['best_val_mrr_swap'] == best['val_mrr_swap']
    assert summary['neg_source'] == 'positives' and summary['negative_pool'] == 10
    assert 0.0 <= summary['mean_hard_fraction'] <= 1.0
    assert json.loads((run / 'config.json').read_text())['args']['select'] == 'gain'
    assert score_panels.main(['--run', str(run), '--data', str(data_dir), '--device', 'cpu']) == 0
    result = json.loads((run / 'panels.json').read_text())
    assert set(result) == {'np_b', 'holdout_b', 'xinst_a'}
    for name, r in result.items():
        assert r['n'] == 2 and 0.0 <= r['mrr'] <= 1.0
        assert r['n_matched'] == (1 if name == 'xinst_a' else 2)  # xinst_a truth K43 is a training positive
        assert r['gain'] == pytest.approx(r['mrr'] - r['mrr_swap'])
        _, cands = panels.load_panel(data_dir, name)
        for kind in ('', '.swap'):
            scores = pd.read_parquet(run / 'scores' / f'{name}{kind}.parquet')
            assert len(scores) == len(cands) and scores['score'].notna().all()
        m = pd.read_parquet(run / 'scores' / f'{name}.metrics.parquet').set_index('query_id')
        assert m.loc[f'{name}:2', 'n_matched'] == 1 and m.loc[f'{name}:2', 'n_candidates'] == 4
        assert {'rr', 'rr_matched', 'rr_swap', 'gain', 'mode', 'rr_lab_in_train'} <= set(m.columns)


def test_train_similar_negatives_with_coconut_weighting(data_dir, tmp_path):
    build_neighbors.build(str(data_dir), m=4)
    run = tmp_path / 'run_s'
    args = ['--data', str(data_dir), '--run', str(run), '--max-epochs', '2', '--eval-every', '50', '--device', 'cpu',
            '--workers', '0', '--batch', '5', '--k-neg', '5', '--warmup', '2', '--d', '32', '--layers', '1',
            '--heads', '4', '--ff', '64', '--emb', '16', '--neg-strategy', 'similar', '--similar-frac', '0.4',
            '--np-weight', '3']
    assert train.main(args) == 0
    summary = json.loads((run / 'summary.json').read_text())
    assert (summary['neg_strategy'], summary['similar_frac'], summary['np_weight']) == ('similar', 0.4, 3.0)
    # 10 instances, 6 with a COCONUT positive (K44..K49); only K43..K49 have usable neighbors (K00/K01 list each other,
    # excluded as the same group; K40 has no eligible same-formula row)
    assert summary['coconut_fraction_instances'] == 0.6 and 0.0 <= summary['coconut_fraction_drawn'] <= 1.0
    assert 0.0 < summary['mean_similar_fraction'] <= min(0.4 + 1e-6, summary['mean_hard_fraction'])
    lines = [json.loads(x) for x in (run / 'metrics.jsonl').read_text().splitlines()]
    assert all(0.0 < x['train_similar_fraction'] <= 0.4 + 1e-6 for x in lines)
    config = json.loads((run / 'config.json').read_text())
    assert (config['neg_strategy'], config['similar_frac'], config['np_weight']) == ('similar', 0.4, 3.0)
