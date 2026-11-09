"""Data-free tests of the r0b engine-1 ranker jobs (kaggle_jobs/e1_ranker): recipe constants, kernels, acceptance summary."""
import ast
import importlib.util
import json
import os
import sys
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
JOBS = os.path.join(SOL, 'kaggle_jobs', 'e1_ranker')


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(JOBS, file))
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


B = _load('e1ranker_build_job', 'build_job.py')
A = _load('e1ranker_accept_job', 'accept_job.py')
R0A = json.load(open(os.path.join(SOL, 'r0', 'manifest.r0a.json')))
R0B = json.load(open(os.path.join(SOL, 'r0', 'manifest.r0b.json')))
art = lambda m, i: next(a for a in m['artifacts'] if a['id'] == i)
FAKE_CODE = {'ahmedberatozer-casmi26-training-code/fe_v4/simulate_v1ctx.py': dict(sha256='0' * 64, size=1)}
PUB_JSON = os.path.join(B.E1.AHMED_SRC, 'fe_v4', 'ranker_v4b.json')


def test_recipe_matches_the_authors_records():
    assert (B.SEED, B.NSHARD) == (21, 6)                              # launch_sim1x.sh: seed 21 default, NSHARD 6
    assert sorted(s for k in range(B.SIM_KERNELS) for s in B.shards_of(k)) == list(range(B.NSHARD))
    assert B.FIT_ARGS[:6] == ['--rounds', '500', '--lr', '0.03', '--seeds', '0,1,2,3']
    assert B.FAMS_BUILD == 'ids,' + B.FAMS_FIT and B.FAMS_FIT.split(',') == A.FAMILIES
    assert B.HARD_CAP_H + 0.4 < B.SESSION_H
    if os.path.exists(PUB_JSON):                                      # the author's record of the public fit
        pub = json.load(open(PUB_JSON))
        assert pub['fams'] == B.FAMS_FIT.split(',') and pub['rounds'] == 500 and pub['seeds'] == '0,1,2,3'
        assert (pub['n_groups'], pub['n_rows'], len(pub['features'])) == (
            B.PUBLIC_RANKER['n_groups'], B.PUBLIC_RANKER['n_rows'], B.PUBLIC_RANKER['n_features'])


def test_nets_are_the_pinned_ones():
    assert B.OUR_NETS['fpnet_a.pt'][1] == art(R0B, '#6-fe-A')['sha256'] == art(R0B, '#6-v3-fpnet-0')['sha256']
    assert B.OUR_NETS['fpnet_b.pt'][1] == art(R0B, '#6-fe-B')['sha256']
    assert B.FE_D[1] == art(R0B, '#8-fe-D')['sha256'] == art(R0A, '#8-fe-D')['sha256']
    assert B.V4B_MANIFEST_SHA == art(R0A, '#2-v4b-manifest')['sha256']
    pub, ours = A.ARMS['public'], A.ARMS['ours']
    for k, i in (('A', '#6-fe-A'), ('B', '#6-fe-B'), ('ranker', '#9-ranker-v4b'), ('full1', '#7-fpnet-full1')):
        assert pub[k][1] == art(R0A, i)['sha256'], k
    assert ours['full1'][1] == art(R0B, '#7-fpnet-full1')['sha256'] and ours['A'][1] == B.OUR_NETS['fpnet_a.pt'][1]
    assert ours['ranker'][1] is None                                   # ours: recorded in the kernel, checked by the assembler


def test_kernels_compile_and_mount_what_they_say():
    with tempfile.TemporaryDirectory() as d:
        for k in range(B.SIM_KERNELS):
            slug = B.SIM_SLUG.format(k)
            text = B.kernel_text('sim', FAKE_CODE, 'u', slug, 'abc', shards=B.shards_of(k))
            ast.parse(text)
            assert f'SHARDS = {B.shards_of(k)!r}' in text and "'--seed', str(SEED)" in text
            kd = B.write_kernel(d, slug, text, 'u', True, B.datasets('u'))
            meta = json.load(open(os.path.join(kd, 'kernel-metadata.json')))
            assert meta['enable_gpu'] and meta['machine_shape'] == 'NvidiaTeslaT4' and meta['is_private'] and not meta['enable_internet']
            assert meta['docker_image'] == R0B['docker_image']
        text = B.kernel_text('fit', FAKE_CODE, 'u', B.FIT_SLUG, 'abc', sim_sources=['u/' + B.SIM_SLUG.format(k) for k in range(3)])
        ast.parse(text)
        for s in ('build_feats.py', 'train_v4_ranker.py', "'--no_lock'", 'v4b_only.txt', "ours['features'] == pub['features']"):
            assert s in text, s
        # the fit's run.json carries what r0/datasets.py assemble --ranker checks: status, output sha256, the nets' sha256
        assert "status='complete'" in text and "inputs=dict(nets_used" in text and 'output=out' in text
        resume = B.kernel_text('sim', FAKE_CODE, 'u', B.SIM_SLUG.format(0) + '-s2', 'abc', shards=[0, 3], resume_from='u/' + B.SIM_SLUG.format(0))
        ast.parse(resume)
        assert B.SIM_SLUG.format(0) in resume.split('ALLOWED_MOUNTS = ')[1].split('\n')[0]


def test_accept_kernels():
    with tempfile.TemporaryDirectory() as d:
        orig = B.E1.write_code_dataset
        B.E1.write_code_dataset = lambda out, user: (None, FAKE_CODE)
        try:
            for arm in ('public', 'ours'):
                kd = A.kernel(arm, d, 'u')
                text = open(os.path.join(kd, os.path.basename(kd) + '.py')).read()
                ast.parse(text)
                meta = json.load(open(os.path.join(kd, 'kernel-metadata.json')))
                assert meta['enable_gpu'] is False and f"ARM = {arm!r}" in text
                if arm == 'public':
                    assert A.FULL1 in meta['dataset_sources'] and B.ENGINE1 not in meta['dataset_sources']
                else:
                    assert B.ENGINE1 in meta['dataset_sources'] and meta['kernel_sources'] == [f'u/{B.FIT_SLUG}']
        finally:
            B.E1.write_code_dataset = orig


def _arm(ranks, sets, sids, regimes, folds):
    n = len(ranks)
    return dict(set=np.array(sets), fold=np.array(folds), sid=np.array(sids), regime=np.array(regimes), qlib=np.zeros(n, int),
                seed=np.full(n, 22), rank=np.array(ranks), n_cand=np.full(n, 50), sec=np.ones(n))


def test_summarize_pass_rule_and_alignment():
    sets = ['H'] * 6 + ['S'] * 4
    sids = [1, 1, 2, 2, 3, 3, 4, 5, 6, 7]
    reg = ['c1', 'c2', 'c1', 'c2', 'c3', 'c3', 'c1', 'c1', 'c2', 'c2']
    folds = ['twin'] * 6 + ['np', 'np', 'nplib', 'nplib']
    pub = _arm([1, 2, 1, 3, 0, 5, 1, 2, 1, 1], sets, sids, reg, folds)
    same = A.summarize(pub, dict(pub), 'ab' * 32)
    assert same['pass'] and same['ranker_sha256'] == 'ab' * 32
    assert same['sets']['H']['diff'] == 0.0 and set(same['sets']['H']['strata']) == {'c1', 'c2', 'c3'}
    assert set(same['sets']['S']['strata']) == {'np', 'nplib'}
    worse = dict(pub, rank=np.array([1, 2, 1, 3, 0, 5, 30, 30, 30, 30]))     # every S query lost: clearly worse
    res = A.summarize(pub, worse)
    assert not res['pass'] and res['sets']['H']['pass_'] and not res['sets']['S']['pass_']
    with pytest.raises(SystemExit):
        A.summarize(pub, dict(pub, sid=np.array(sids[::-1])))                  # different queries are refused
