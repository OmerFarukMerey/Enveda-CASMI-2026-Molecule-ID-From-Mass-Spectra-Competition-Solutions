"""GL_CKPT: the default config calls GLACIER exactly as before (no --ckpt); the flag passes `--ckpt <resolved file>` to
every run_gl call, fails a commit run that got no GLACIER scores, and build_notebook attaches the weights dataset.

The GLACIER part of nb/07_rescore.py runs here with a recording stand-in for gl_fuse.
usage: python -m pytest tests/test_gl_ckpt.py
"""
import json, os, subprocess, sys, types

import pytest

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELL = os.path.join(SOL, 'nb', '07_rescore.py')
PATTERN = 'casmi26-fmadapt-glacier/**/glacier_ft.pt'
FILES = {'casmi26-glacier/**/gl_runner.py': '/kaggle/input/casmi26-glacier/gl_runner.py',
         PATTERN: '/kaggle/input/casmi26-fmadapt-glacier/glacier_ft.pt'}


def load_cfg(**over):
    ns = {}
    exec(open(os.path.join(SOL, 'nb', '00_config.py'), encoding='utf-8').read(), ns)
    return dict(ns['CFG'], **over)


def gl_code():
    """The cell's GLACIER blocks: the main run (from GL_ARGS to the FRAG block) and the VAL_EXTRAS [M+H]+ run."""
    src = open(CELL, encoding='utf-8').read()
    return (src[src.index('GL_ARGS = []'):src.index('FRAG = {}')] +
            src[src.index('GL_MH = {}'):src.index("log('ICE molecules'")])


def run_cell(monkeypatch, cfg, scores=None, is_rerun=False):
    calls = []

    def run_gl(pkg, items, **kw):
        calls.append(dict(kw, pkg=pkg, n=len(items)))
        return {'m1': {'C': 0.5}} if scores is None else scores

    monkeypatch.setitem(sys.modules, 'gl_fuse', types.SimpleNamespace(run_gl=run_gl))
    item = {'mid': 'm1', 'cands': ['C'], 'spectra': [{'adduct': '[M+H]+'}]}
    ns = dict(CFG=cfg, items=[item], items_native=[item], IS_RERUN=is_rerun, WORK='/kaggle/working',
              ICE_PKG='/kaggle/input/casmi26-iceberg', find=FILES.__getitem__, sha256=lambda p: '0123456789abcdef' * 4,
              log=lambda *a: None, dump=lambda *a: None, os=os, sys=types.SimpleNamespace(path=[]),
              gc=types.SimpleNamespace(collect=lambda: 0),
              torch=types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None)))
    exec(gl_code(), ns)
    return calls, ns


def test_default_calls_unchanged_and_flag_adds_ckpt(monkeypatch):
    extras = dict(VALIDATION=True, VAL_EXTRAS=True)            # also exercises the [M+H]+ extra run
    base, _ = run_cell(monkeypatch, load_cfg(**extras))
    flag, _ = run_cell(monkeypatch, load_cfg(GL_CKPT=PATTERN, **extras))
    assert len(base) == len(flag) == 2
    for b, f in zip(base, flag):
        assert list(b['extra_args']) == list(())                # = run_gl's default: the command line is unchanged
        assert f['extra_args'] == ['--ckpt', FILES[PATTERN]]
        assert {k: v for k, v in b.items() if k != 'extra_args'} == {k: v for k, v in f.items() if k != 'extra_args'}


def test_flag_without_scores_fails_commit_run_only(monkeypatch):
    with pytest.raises(RuntimeError, match='GL_CKPT'):
        run_cell(monkeypatch, load_cfg(GL_CKPT=PATTERN), scores={})
    _, ns = run_cell(monkeypatch, load_cfg(GL_CKPT=PATTERN), scores={}, is_rerun=True)
    assert ns['GL_SCORES'] == {}                                # hidden rerun: the team's ICE-only fallback
    _, ns = run_cell(monkeypatch, load_cfg(), scores={})
    assert ns['GL_SCORES'] == {}


def test_missing_weights_stop_the_run(monkeypatch):
    with pytest.raises(KeyError):                               # find() raises FileNotFoundError on Kaggle
        run_cell(monkeypatch, load_cfg(GL_CKPT='casmi26-fmadapt-glacier/**/missing.pt'))


def build_sources(tmp_path, *sets):
    args = [sys.executable, os.path.join(SOL, 'tools', 'build_notebook.py'), '--user', 'u', '--out', str(tmp_path)]
    for s in sets:
        args += ['--set', s]
    subprocess.run(args, check=True, capture_output=True)
    return json.load(open(os.path.join(tmp_path, 'kernel-metadata.json')))['dataset_sources']


def test_build_attaches_weights_dataset_only_with_flag(tmp_path):
    plain = build_sources(tmp_path / 'a', 'GL_LAM=1.0')
    flag = build_sources(tmp_path / 'b', 'GL_LAM=1.0', f'GL_CKPT="{PATTERN}"')
    assert flag == plain + ['ilkeryasin8/casmi26-fmadapt-glacier']
