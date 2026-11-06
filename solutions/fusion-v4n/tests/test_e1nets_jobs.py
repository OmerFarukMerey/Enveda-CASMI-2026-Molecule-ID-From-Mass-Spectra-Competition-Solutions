"""Data-free tests of the r0b FPNet job builder and acceptance summary (kaggle_jobs/e1_nets)."""
import json
import os
import sys

import numpy as np
import pytest

import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
JOBS = os.path.join(os.path.dirname(HERE), 'kaggle_jobs', 'e1_nets')


def _load(name, file):
    # loaded by path under a unique name: other job folders also have a build_job.py
    spec = importlib.util.spec_from_file_location(name, os.path.join(JOBS, file))
    mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    return mod


B = _load('e1nets_build_job', 'build_job.py')
A = _load('e1nets_accept_job', 'accept_job.py')

HAVE_SRC = os.path.exists(os.path.join(B.AHMED_SRC, 'scripts', '06_train_fpnet.py')) and os.path.exists(B.DMITRI_SRC)


def test_recipes_match_the_authors_records():
    assert B.NETS['a']['seed'] == 7 and B.NETS['a']['args'] == ['--steps', '40000']
    assert B.NETS['b']['seed'] != 7
    assert B.NETS['full1']['args'][B.NETS['full1']['args'].index('--holdout') + 1] == ''
    f = B.NETS['fold0']['args']
    assert f[f.index('--max_steps') + 1] == '82855' and f[f.index('--seed') + 1] == '0'
    assert B.HARD_CAP_H + 0.3 < B.SESSION_H and float(f[f.index('--hours') + 1]) < B.HARD_CAP_H


def test_fp16_patch_only_touches_precision():
    src = ("    start = 0\n        with torch.autocast('cuda', dtype=torch.bfloat16):\n            z, el = model(*inp)\n"
           "        loss.backward()\n        opt.step()\n")
    out = B.fp16_copy(src)
    assert 'bfloat16' not in out and 'float16' in out and 'GradScaler' in out and '_scaler.step(opt)' in out
    with pytest.raises(AssertionError):
        B.fp16_copy(src + src)          # an anchor that is not unique must refuse


def test_boot_diff_clusters_structures():
    d = np.array([1.0, 1.0, 0.0, 0.0]); sid = np.array([1, 1, 2, 2])
    m, lo, hi = A.boot_diff(d, sid, n_boot=500)
    assert m == 0.5 and 0.0 <= lo <= hi <= 1.0
    m, lo, hi = A.boot_diff(np.zeros(10), np.arange(10))
    assert (m, lo, hi) == (0.0, 0.0, 0.0)


def test_summarize_pass_rule():
    r = lambda *v: np.array(v)
    good = dict(np_public=r(1, 2, 3, 30), np_ours=r(1, 2, 3, 30), np_sid=r(0, 1, 2, 3))

    class Z(dict):
        files = property(lambda self: list(self))
    assert A.summarize_net(Z(good))['pass']
    bad = dict(np_public=r(*[1] * 50), np_ours=r(*[2] * 50), np_sid=np.arange(50))
    s = A.summarize_net(Z(bad))
    assert not s['pass'] and s['strata']['np']['clearly_worse'] and s['all']['diff'] == -0.5


@pytest.mark.skipif(not HAVE_SRC, reason='authors\' code not under data/')
def test_generated_kernels(tmp_path):
    B.main(['--out', str(tmp_path)])
    B.main(['--out', str(tmp_path), '--smoke'])
    A.main(['kernel', '--out', str(tmp_path)])
    for k in list(B.NETS) + ['smoke', 'accept']:
        slug = B.NETS[k]['kernel'] if k in B.NETS else (B.SMOKE['kernel'] if k == 'smoke' else A.SLUG)
        meta = json.load(open(tmp_path / slug / 'kernel-metadata.json'))
        assert meta['is_private'] and not meta['enable_internet']
        assert meta['enable_gpu'] == (k != 'accept')
        compile(open(tmp_path / slug / meta['code_file']).read(), slug, 'exec')
    src = json.load(open(tmp_path / B.CODE_SLUG / 'SOURCES.json'))
    assert not any(f.endswith('.pt') for f in src['files'])          # no weight is copied into the code dataset
    assert json.load(open(tmp_path / B.CODE_SLUG / 'dataset-metadata.json'))['isPrivate']
