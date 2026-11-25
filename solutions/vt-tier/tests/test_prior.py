"""Data-free regression tests for the virtual-tier route prior and its Kaggle package."""
from __future__ import annotations

import argparse
import ast
import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem

from test_generate import DERIVE

SOLUTION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOLUTION / 'prior'))

import build_prior  # noqa: E402
import train_prior  # noqa: E402
from prior_features import PRODUCT_NAMES, pack_smiles, product_features, product_signature  # noqa: E402
from prior_report import match_sample, tier_statistics  # noqa: E402
from tier import TRANSFORMS, Tier, inchi14, sha256  # noqa: E402


def test_packed_product_features():
    smiles = [b'[13CH3][nH]1c(Cl)cc(Br)c1', b'[Sc].[NH4+].[Cl-]', b'C%12CC%12', b'Cc1ncccc1']
    x = product_features(*pack_smiles(smiles))
    cols = {k: x[:, i].tolist() for i, k in enumerate(PRODUCT_NAMES)}
    assert cols['product_bytes'] == list(map(len, smiles))
    assert cols['product_C'] == [5, 0, 3, 6]
    assert cols['product_H'] == [2, 1, 0, 0]  # explicit H symbols, not hydrogen stoichiometry
    assert cols['product_N'] == [1, 1, 0, 1]
    assert cols['product_Cl'] == [1, 1, 0, 0] and cols['product_Br'] == [1, 0, 0, 0]
    assert cols['product_aromatic'] == [5, 0, 0, 6]
    assert cols['product_ring_digits'] == [2, 0, 4, 2]
    a, b = product_signature(product_features(*pack_smiles([b'O=c1cccc[nH]1', b'Oc1ccccn1'])))
    assert a == b


def test_parent_folds_and_positive_partition():
    keys = ['A', 'C', 'B', 'A', 'D', 'E', 'F', 'G', 'H', 'B']
    folds = train_prior.parent_folds(keys, 3, np.random.default_rng(4))
    assert len(set(folds)) == 3
    assert folds[0] == folds[3] and folds[2] == folds[9]
    assert np.ptp(np.bincount(folds[np.unique(keys, return_index=True)[1]])) <= 1
    mask, npar = train_prior.positive_groups(np.array([0, 0, 2]), np.array([44, 3, 8], np.uint8))
    assert mask.tolist() == [(1 << 44) | 8, (1 << 44) | 8, 1 << 8]
    assert npar.tolist() == [2, 2, 1]


def _write_tier(directory, masses, smiles, **fields):
    directory.mkdir(parents=True)
    raw, offset = pack_smiles([s.encode('ascii') for s in smiles])
    for k, x in {'mass': np.asarray(masses, np.float64), 'off': offset, 'smiles': raw, **fields}.items():
        np.save(directory / f'vt_{k}.npy', x)
    return directory / 'vt_mass.npy'


def test_exact_match_and_top_ties(tmp_path):
    masses = np.repeat(np.arange(125, dtype=np.float64), 2)
    smiles = ['C', 'N'] * 125
    mask = np.tile(np.array([1, 3], np.uint64), 125)
    pc = np.tile(np.array([0, 1], np.uint8), 125)
    tier = Tier(_write_tier(tmp_path / 'own', masses, smiles, tfmask=mask, pc=pc), ('tfmask', 'pc'))
    ref = Tier(_write_tier(tmp_path / 'ref', [0.0, 0.000003, 2.1], ['N', 'C', 'C']))
    assert match_sample(tier, ref, np.array([0, 1, 4]), 5e-6).tolist() == [[0, 1], [1, 0]]
    scores = np.ones(250, np.float16) * -8
    scores[[2, 3, 33, 110]] = 0
    scores[249] = 1
    stats, = tier_statistics(tier, [scores], ['common', 'half'], batch=10)
    assert stats['top_1pct_rows'] == 3
    assert stats['top_1pct_cutoff'] == 0
    assert stats['top_1pct_by_transform']['half'] == {'tier_rows': 125, 'top_rows': 2, 'enrichment': (2 / 3) / .5}
    assert stats['mean_logit_by_pc'] == {'0': -984 / 125, '1': -975 / 125}


def test_train_score_holdout_and_package(tmp_path):
    root = tmp_path / 'input'
    hold_smiles = ['Oc1ccc(O)cc1', 'O=c1cccc[nH]1']
    hold_keys = [inchi14(Chem.MolFromSmiles(s)) for s in hold_smiles]
    n_pool = 102
    pool_dir = root / 'datasets' / train_prior.POOL
    pool_dir.mkdir(parents=True)
    pool_path = pool_dir / 'pool_meta.parquet'
    pq.write_table(pa.table({'key': hold_keys + [f'POOL{i:010d}' for i in range(2, n_pool)],
                             'smiles': hold_smiles + ['CO'] * (n_pool - 2),
                             'src': np.arange(n_pool) % 3 + 1, 'np_likeness': [None] * 2 + [.1] * (n_pool - 2),
                             'mass': np.arange(n_pool, dtype=np.float64) + 30,
                             'n_heavy': np.full(n_pool, 8), 'formula': ['C6H6O2', 'C5H5NO'] + ['CH4O'] * (n_pool - 2)}),
                   pool_path)
    derive = root / 'datasets' / train_prior.MODELS / 'casmi' / 'derive.py'
    derive.parent.mkdir(parents=True)
    derive.parent.joinpath('__init__.py').touch()
    derive.write_text(DERIVE)
    selection = tmp_path / 'selection.json'
    selection.write_text(json.dumps({'mass': dict.fromkeys(hold_keys, 99), 'mkey': {k: k for k in hold_keys}}))

    own = root / 'notebooks' / train_prior.OWN
    n = 401
    smiles = ['COc1ccc(O)cc1', 'Oc1ccccn1', 'CCO'] + ['CCCl', 'CO'] * ((n - 3) // 2)
    raw_keys = [inchi14(Chem.MolFromSmiles(s), metric=False) for s in smiles]
    parents = (np.arange(n) % (n_pool - 2) + 2).astype(np.int32)
    parents[2] = 0
    tf = np.arange(n, dtype=np.uint64) % 2
    _write_tier(own, np.arange(n), smiles, parent=parents, npar=np.ones(n, np.uint16),
                tfmask=np.uint64(1) << tf, rawkey=np.asarray(raw_keys, 'S14'), pc=tf.astype(np.uint8))
    np.save(own / 'vt_poolhit_prod.npy', np.arange(n_pool, dtype=np.int32))
    np.save(own / 'vt_poolhit_parent.npy', np.roll(np.arange(n_pool, dtype=np.int32), 4))
    np.save(own / 'vt_poolhit_tf.npy', np.zeros(n_pool, np.uint8))
    (own / 'vt_tf_names.json').write_text(json.dumps(TRANSFORMS))
    manifest_path = own / 'MANIFEST.json'
    manifest_path.write_text(json.dumps({'rows': n, 'pool_size': n_pool, 'poolhit_rows': n_pool,
                                         'pool_sha256': sha256(pool_path), 'derive_sha256': sha256(derive),
                                         'merge_size_limits': {},
                                         'policy': {'parent_order': 'stored', 'smiles_mode': 'nonisomeric',
                                                    'max_products': 64, 'dedupe': 'raw_key', 'pool_filter': 'raw_key',
                                                    'pubchem_match': 'raw_key', 'pubchem_tables': ['base'], 'mass': 'product'}}))
    _write_tier(root / 'datasets' / train_prior.REFERENCE, np.arange(n), smiles)
    ref_lp = root / 'datasets' / train_prior.REFERENCE_PRIOR
    ref_lp.mkdir(parents=True)
    np.save(ref_lp / 'vt_lp_e1.npy', tf.astype(np.float16))

    out = tmp_path / 'out'
    args = argparse.Namespace(input=root, out=out, selection=selection, workers=2, folds=2, rounds=6, batch=64,
                              negative_sample=n, match_sample=n, seed=7)
    report = train_prior.run(args)
    assert report == json.loads((out / 'vt_prior_report.json').read_text())
    assert report['tier_rows'] == report['reference']['matched_rows'] == n
    assert report['merge_manifest_sha256'] == sha256(manifest_path)
    assert report['holdout']['first_parent'] == 1
    assert report['holdout']['other_parent_only'] == 1
    assert report['holdout']['product_only'] == 1
    assert report['holdout']['removed_positive_routes'] == 4
    assert report['holdout']['removed_sampled_negative_rows'] == 3
    assert len(report['features']) == len(set(report['features']))
    assert not any('pubchem' in x or 'pc' in x for x in report['features'])
    for name in train_prior.OUTPUTS:
        lp = np.load(out / f'vt_lp_{name}.npy')
        assert lp.shape == (n,) and lp.dtype == np.float16 and np.isfinite(lp).all()
        assert .5 < report['priors'][name]['held_out_fold_auc'] <= 1
        assert sum(f['validation_negative_sample_rows'] for f in report['priors'][name]['folds']) == (n if name == 'full' else n - 3)

    build_prior.build(out, selection)
    meta = json.loads((out / 'kernel-metadata.json').read_text())
    assert meta['kernel_sources'] == [train_prior.OWN]
    assert set([train_prior.REFERENCE, train_prior.REFERENCE_PRIOR]) <= set(meta['dataset_sources'])
    assert meta['is_private'] and not meta['enable_gpu'] and not meta['enable_internet']
    text = (out / 'run.py').read_text()
    compile(text, 'run.py', 'exec')
    files = next(ast.literal_eval(x.value) for x in ast.parse(text).body if isinstance(x, ast.Assign)
                 and x.targets[0].id == 'FILES')
    assert zlib.decompress(base64.b85decode(files['harness/vh3_selection.json'])) == selection.read_bytes()
