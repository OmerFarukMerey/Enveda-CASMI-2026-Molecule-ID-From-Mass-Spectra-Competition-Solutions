"""Data-free tests of the r0b neural spectrum scorer job builder and acceptance summary (kaggle_jobs/scorer)."""
import importlib.util
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = os.path.join(os.path.dirname(HERE), 'kaggle_jobs', 'scorer')


def _load(name, file):
    # loaded by path under a unique name: other job folders also have a build_job.py
    spec = importlib.util.spec_from_file_location(name, os.path.join(JOBS, file))
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


B = _load('scorer_build_job', 'build_job.py')
A = _load('scorer_accept_job', 'accept_job.py')
HAVE_SRC = os.path.exists(os.path.join(B.SAN_SRC, 'train.py'))
PUBLISHED = dict(seed=20261023, epochs=16, steps_per_epoch=500, patience=4, holdout_hours=3.0, refit_hours=3.0, batch_size=96, lr=2e-4)


def test_recipes_follow_the_published_configs():
    s16, s80 = B.net_cfg(PUBLISHED, 's16'), B.net_cfg(PUBLISHED, 's80')
    assert s16['epochs'] == 16 and s16['seed'] != 20261023 and (s16['holdout_hours'], s16['refit_hours']) == (3.0, 3.0)
    assert s80['epochs'] == 80 and s80['seed'] == 20261023 and (s80['holdout_hours'], s80['refit_hours']) == (5.0, 6.0)
    for c in (s16, s80):        # nothing else moves away from the published config
        assert {k for k in c if c[k] != PUBLISHED.get(k)} <= {'seed', 'epochs', 'holdout_hours', 'refit_hours'}
        assert c['patience'] == 4 and c['steps_per_epoch'] == 500
    sm = B.net_cfg(PUBLISHED, 's16', smoke=True)
    assert sm['epochs'] * sm['steps_per_epoch'] == B.SMOKE['steps'] and sm['seed'] == s80['seed']
    assert B.SPLIT_SEED == PUBLISHED['seed']
    for n in B.NETS.values():   # each net fits one session below the hard cap
        assert n['cfg']['holdout_hours'] + n['cfg']['refit_hours'] + 0.3 < B.HARD_CAP_H < B.SESSION_H - 0.3
    assert B.NETS['s16']['bundle'] == 'casmi_spectrum_model_r0' and B.NETS['s16']['dataset'] == 'casmi26-r0-scorer'


def test_prepare_patch_only_adds_the_alias():
    src = "ALIASES={'smiles':['smiles','canonical_smiles'],'mzs':['ms2_mzs','mzs'],\n"
    out = B.prepare_patch(src)
    assert out == "ALIASES={'smiles':['smiles','canonical_smiles','normalized_smiles'],'mzs':['ms2_mzs','mzs'],\n"
    with pytest.raises(AssertionError):
        B.prepare_patch(src + src)          # an anchor that is not unique must refuse
    with pytest.raises(AssertionError):
        B.prepare_patch(out)                # already patched: the anchor is gone


def test_digests_are_content_not_bytes():
    pd = pytest.importorskip('pandas')
    a = pd.DataFrame(dict(key=['A', 'B'], split=['train', 'validation']))
    assert B.frame_digest(a, ['key', 'split']) == B.frame_digest(a.copy(), ['key', 'split'])
    assert B.frame_digest(a, ['key', 'split']) != B.frame_digest(a.iloc[::-1], ['key', 'split'])

    class Z(dict):
        files = property(lambda self: list(self))
    z1 = Z({'10': np.array([10, 3]), '2': np.array([2, 5])}); z2 = Z({'2': np.array([2, 5]), '10': np.array([10, 3])})
    assert B.candidates_digest(z1) == B.candidates_digest(z2)


def test_pessimistic_ranks_and_blend():
    sc = np.array([[1.0, 1.0, 0.5], [2.0, 1.0, 3.0], [5.0, 1.0, 0.0]])
    assert A.ranks(sc).tolist() == [2, 2, 1]
    assert A.rank_from_order(A.order_pessimistic(sc)).tolist() == [2, 2, 1]
    rng = np.random.default_rng(0)
    pub = rng.normal(size=(50, 256))
    assert np.array_equal(A.blend_ranks_2_25(pub, pub), A.ranks(pub))      # blending a scorer with itself changes nothing
    assert np.array_equal(A.blend_ranks_full(pub, pub), A.ranks(pub))
    # leader pinned: a truth at rank 1 of the public order stays there whatever the second scorer says
    p = np.zeros((1, 30)); p[0, 0] = 9; p[0, 1:] = np.linspace(1, 0, 29); o = -p
    assert A.blend_ranks_2_25(p, o)[0] == 1
    # truth at public rank 2 that the second scorer ranks first among ranks 2-25 rises no higher than 2
    p = np.zeros((1, 30)); p[0, 1] = 9; p[0, 0] = 8; p[0, 2:] = np.linspace(7, 0, 28); o = p.copy(); o[0, 0] = 100
    assert A.ranks(p)[0] == 2 and A.blend_ranks_2_25(p, o)[0] == 2
    # truth at public rank 3 promoted to 2 by the second scorer
    p = np.zeros((1, 30)); p[0, 1] = 9; p[0, 2] = 8.5; p[0, 0] = 8; p[0, 3:] = np.linspace(7, 0, 27); o = p.copy(); o[0, 0] = 100
    assert A.ranks(p)[0] == 3 and A.blend_ranks_2_25(p, o)[0] == 2


def test_boot_diff_clusters_structures():
    m, lo, hi = A.boot_diff(np.array([1.0, 1.0, 0.0, 0.0]), np.array([1, 1, 2, 2]), n_boot=500)
    assert m == 0.5 and 0.0 <= lo <= hi <= 1.0
    assert A.boot_diff(np.zeros(10), np.arange(10)) == (0.0, 0.0, 0.0)


def _fake(n, scores):
    rng = np.random.default_rng(1)
    return dict(scores=scores, keep=np.ones(n, bool), qid=np.arange(n), mass=rng.uniform(100, 900, n),
                n_same=rng.integers(0, 64, n), diag=np.arange(n) < n // 2)


def test_summarize_pass_rule():
    n = 400; rng = np.random.default_rng(2)
    pub = rng.normal(size=(n, 256)); pub[:, 0] += 2.5
    worse = pub.copy(); worse[:, 0] -= 3.0
    S = {'public_best': _fake(n, pub), 'public_final': _fake(n, pub), 's16_best': _fake(n, pub.copy()), 's16_final': _fake(n, pub.copy()),
         's80_best': _fake(n, worse)}
    r = A.summarize(S)
    assert r['nets']['s16']['pass'] and r['nets']['s16']['decision']['all']['diff'] == 0.0
    assert r['nets']['s16']['lever'] == 'no evidence'                   # identical scorers: no blend gain
    s80 = r['nets']['s80']
    assert not s80['pass'] and s80['decision']['all']['diff'] < -0.1
    assert any(v['clearly_worse'] for v in s80['decision']['strata'].values())
    assert set(s80['decision']['strata']) == {'diag1000', 'mass_lt300', 'mass_300_500', 'mass_ge500', 'isomers_0', 'isomers_1_31', 'isomers_ge32'}
    assert 'info_final_vs_public_final_in_sample' in r['nets']['s16'] and 'info_final_vs_public_final_in_sample' not in s80


def test_runner_and_bodies_compile():
    for name in ('RUNNER', 'COMMON', 'PREP_BODY', 'TRAIN_BODY'):
        compile(getattr(B, name), name, 'exec')
    compile(A.KBODY, 'KBODY', 'exec')


@pytest.mark.skipif(not HAVE_SRC, reason="sanpier's code not under data/")
def test_generated_kernels(tmp_path):
    B.main(['--out', str(tmp_path), '--smoke'])
    A.main(['kernel', '--out', str(tmp_path)])
    B.main(['--out', str(tmp_path), '--nets', 's80', '--resume_from', f'{B.USER}/{B.NETS["s80"]["kernel"]}'])
    slugs = {B.PREP['kernel']: False, B.SMOKE['kernel']: True, A.SLUG: False, B.NETS['s80']['kernel'] + '-s2': True,
             **{n['kernel']: True for n in B.NETS.values()}}
    for slug, gpu in slugs.items():
        meta = json.load(open(tmp_path / slug / 'kernel-metadata.json'))
        assert meta['is_private'] and not meta['enable_internet'] and meta['enable_gpu'] == gpu
        assert meta.get('machine_shape') == ('NvidiaTeslaT4' if gpu else None)
        assert f'{B.USER}/{B.CODE_SLUG}' in meta['dataset_sources']
        text = open(tmp_path / slug / meta['code_file']).read()
        compile(text, slug, 'exec')
        if gpu:      # training kernels: competition, code dataset, prep output (+ first session); no third-party weight
            assert meta['dataset_sources'] == [f'{B.USER}/{B.CODE_SLUG}'] and meta['competition_sources'] == [B.COMP]
            assert f'{B.USER}/{B.PREP["kernel"]}' in meta['kernel_sources']
    prep = json.load(open(tmp_path / B.PREP['kernel'] / 'kernel-metadata.json'))
    assert prep['dataset_sources'] == sorted([f'{B.USER}/{B.CODE_SLUG}', B.WHEEL]) and prep['kernel_sources'] == []
    s2 = json.load(open(tmp_path / (B.NETS['s80']['kernel'] + '-s2') / 'kernel-metadata.json'))
    assert f'{B.USER}/{B.NETS["s80"]["kernel"]}' in s2['kernel_sources']
    acc = json.load(open(tmp_path / A.SLUG / 'kernel-metadata.json'))
    assert B.SANPIER in acc['dataset_sources'] and not acc['enable_gpu']
    src = json.load(open(tmp_path / B.CODE_SLUG / 'SOURCES.json'))
    assert not any(f.endswith(('.pt', '.parquet', '.npz', '.csv')) for f in src['files'])     # no weight, no data
    assert json.load(open(tmp_path / B.CODE_SLUG / 'dataset-metadata.json'))['isPrivate']
    assert B.sha256(tmp_path / B.CODE_SLUG / B.SAN_DIR / 'train.py') == B.SAN_FILES['train.py']
    patched = B.prepare_patch(open(tmp_path / B.CODE_SLUG / B.SAN_DIR / 'prepare.py').read())
    assert B.sha256_bytes(patched.encode()) == B.PREPARE_SHA_AFTER
