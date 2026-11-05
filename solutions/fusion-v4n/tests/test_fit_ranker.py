"""clean/fit_ranker.py: feature choice, key-deduplicated MRR, scaffold-grouped folds, and an end-to-end fit on synthetic rows
written by ranker_rows.write_shard whose export loads with ranker_infer.OurRanker.load and scores.

No competition data (RDKit and LightGBM only). usage: python tests/test_fit_ranker.py   (or pytest)
"""
import json, os, sys, tempfile

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SOL, 'nb', 'embed')); sys.path.insert(0, os.path.join(SOL, 'clean'))
import numpy as np
import fit_ranker as FR
import ranker_infer
import ranker_rows as RR


def test_model_features():
    U = ['list_id', 'label', 'inj', 'pid', 'key', 'x__fz', 'x__mass_ppm', 'x__mass_ppm_rank', 'x__target_mass', 'x__fp_bits', 'x__fr_n',
         'x__xs_max', 'model_views__a', 'e__fg_size', 'j__inj']
    assert FR.model_features(U) == ['x__fz', 'x__mass_ppm_rank', 'model_views__a', 'e__fg_size', 'j__inj']
    assert FR.model_features(U, join=False) == ['x__fz', 'x__mass_ppm_rank', 'model_views__a', 'e__fg_size']


def test_list_rr():
    y = np.array([0, 0, 1, 0], bool)
    assert FR.list_rr(np.array([3.0, 2.0, 1.0, 0.0]), y, ['a', 'b', 'c', 'd']) == 1 / 3
    assert FR.list_rr(np.array([3.0, 2.0, 1.0, 0.0]), y, ['a', 'a', 'c', 'd']) == 1 / 2, 'duplicate keys count once'
    assert FR.list_rr(np.array([1.0, 1.0, 1.0, 0.0]), y, ['a', 'b', 'c', 'd']) == 1 / 2, 'three-way tie takes the middle slot'
    assert FR.list_rr(np.array([1.0, 2.0]), np.array([0, 0], bool), ['a', 'b']) == 0.0
    s = np.arange(30, 0, -1).astype(float); yy = np.zeros(30, bool); yy[26] = True
    assert FR.list_rr(s, yy, [str(i) for i in range(30)]) == 0.0, 'beyond 25'


def test_grouped_folds_and_scaffold():
    lab = ['a', 'b', 'a', 'c', 'd', 'b', 'e', 'f', 'g', 'h']
    f = FR.grouped_folds(lab, 5, 0)
    for l in set(lab):
        assert len({f[i] for i in range(len(lab)) if lab[i] == l}) == 1
    assert set(f) == set(range(5)) and np.array_equal(f, FR.grouped_folds(lab, 5, 0))
    assert FR.scaffold_label('CCCCO', 'C4H10O') == 'f:C4H10O'
    assert FR.scaffold_label('Oc1ccccc1', 'C6H6O') == FR.scaffold_label('Nc1ccccc1C', 'C7H9N'), 'generic scaffold: benzene ring'
    assert FR.scaffold_label('Oc1ccccc1') != FR.scaffold_label('C1CCCCC1CC1CCCCC1')


def _synthetic(out, n_mol=60, shards=2, seed=0):
    rng = np.random.default_rng(seed)
    names_x = ['fz', 'fz_rank', 'lib_max', 'lib_max_rank', 'ap', 'ap_rank', 'target_mass']
    names_f = ['model_views__g', 'frag2__h']
    smiles = ['c1ccccc1O', 'C1CCCCC1N', 'CCOC(=O)C', 'c1ccncc1C', 'O=C1CCCC1', 'CCCCCCO']
    for s in range(shards):
        lists, blocks, mols = [], [], []
        for i in range(s, n_mol, shards):
            mol = f'f0_{i}'; mols.append(dict(mol=mol, sid=i, fold='hold', key=f'K{i}', smiles=smiles[i % len(smiles)], formula='C6H6O',
                                              query_lib='x', c1_ok=True, n_spec=3))
            for view in ('c1', 'c2', 'drop'):
                n = int(rng.integers(5, 30)); joined = view != 'c1'
                X = rng.normal(size=(n, len(names_x))).astype(np.float32); F = rng.normal(size=(n, 2)).astype(np.float32)
                ans = int(rng.integers(n)) if view != 'drop' or rng.random() < 0.5 else -1
                if ans >= 0:
                    X[ans, 0] += 2.0                                 # the answer has a higher f.z
                inj, pcr = RR.join_arrays(n, [dict(pc_rank=j) for j in range(3)] if joined else [])
                keys = [f'K{i}' if j == ans else f'D{i}_{j}' for j in range(n)]
                M = RR.feature_matrix(['C6H6O'] * n, X, F, names_x, names_f, inj, pcr)
                lid = f'{mol}|{view}'; y = np.array([k == f'K{i}' for k in keys])
                lists.append(dict(list_id=lid, mol=mol, view=view, n_cand=n, n_inj=int(inj.sum()), lib_max=0.3, lib_gate=0.3, joined=joined,
                                  n_pc=3, has_answer=bool(y.any()), answer_inj=False, answer_in_pc=False, pc_secs=0.0, secs=0.0, error=''))
                blocks.append(dict(list_id=lid, names=RR.universe(names_x, names_f), M=M, y=y, inj=inj, pid=np.arange(n), key=keys))
        RR.write_shard(out, s, lists, blocks, dict(molecules=mols))
    return names_x, names_f


def test_fit_end_to_end():
    tmp = tempfile.mkdtemp(); rows = os.path.join(tmp, 'rows'); model = os.path.join(tmp, 'model')
    names_x, names_f = _synthetic(rows)
    meta = FR.main(['--rows', rows, '--out', model, '--seeds', '2', '--cv_seeds', '1', '--rounds', '20', '--threads', '1', '--folds', '3'])
    feats = json.load(open(os.path.join(model, 'features.json')))
    assert 'x__target_mass' not in feats and 'x__fz' in feats and 'j__inj' in feats and 'e__fg_size' in feats and 'frag2__h' in feats
    R = ranker_infer.OurRanker.load(model)
    assert R.features == feats and len(R.boosters) == 2
    rng = np.random.default_rng(5); X = rng.normal(size=(7, len(names_x))).astype(np.float32); F = rng.normal(size=(7, 2)).astype(np.float32)
    s = R.score(['C6H6O'] * 7, X, F, names_x, names_f, threads=1)
    assert s.shape == (7,) and np.all(np.isfinite(s))
    cv = meta['cv']
    assert cv['all']['mrr'] > cv['all']['mrr_fz'] * 0.5 and cv['c2J']['mrr'] > 0.5, cv
    assert set(meta['lists_by_regime']) == {'c1N', 'c2J', 'dropJ'} and meta['n_molecules'] == 60
    md = open(os.path.join(model, 'TRAINING.md')).read()
    assert 'fit_ranker' in md and 'rows_s000.parquet' in md and 'Out-of-fold' in md
    assert all(len(v) == 64 for v in meta['inputs'].values())


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
