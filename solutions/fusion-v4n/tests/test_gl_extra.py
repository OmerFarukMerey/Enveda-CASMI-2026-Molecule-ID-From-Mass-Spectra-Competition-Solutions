"""GL_EXTRA='gap': molecules without GLACIER input get scores from our weights on every spectrum whose adduct GLACIER
knows (both ion modes, ms-pred adduct names); every other GLACIER score stays as is; default config unchanged.

The GLACIER part of nb/07_rescore.py runs here with stand-ins for gl_fuse.run_gl and gl_extra.run (no model); the
input side uses the real casmi26-iceberg fuse.build_ice_input and the wrapper test the real casmi26-glacier
gl_runner (both from $CASMI_DATA/input/datasets; skipped when absent).
usage: CASMI_DATA=<repo>/data python -m pytest tests/test_gl_extra.py
"""
import importlib, json, os, subprocess, sys, types

import pandas as pd
import pytest

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SOL, 'nb', 'embed')); sys.path.insert(0, os.path.join(SOL, 'tools'))
import gl_extra  # noqa: E402
import paths  # noqa: E402

CELL = os.path.join(SOL, 'nb', '07_rescore.py')
ICE_PKG = os.path.join(paths.INPUT, 'datasets', 'casmi26-iceberg')
GL_PKG = os.path.join(paths.INPUT, 'datasets', 'casmi26-glacier')
CKPT = '/kaggle/input/casmi26-fmadapt-glacier/glacier_ft.pt'
FILES = {'casmi26-glacier/**/gl_runner.py': '/kaggle/input/casmi26-glacier/gl_runner.py',
         'casmi26-fmadapt-glacier/**/glacier_ft.pt': CKPT}
need_ice = pytest.mark.skipif(not os.path.exists(os.path.join(ICE_PKG, 'fuse.py')), reason='casmi26-iceberg absent')
need_gl = pytest.mark.skipif(not os.path.exists(os.path.join(GL_PKG, 'gl_runner.py')), reason='casmi26-glacier absent')


def load_cfg(**over):
    ns = {}
    exec(open(os.path.join(SOL, 'nb', '00_config.py'), encoding='utf-8').read(), ns)
    return dict(ns['CFG'], **over)


def row(mid, adduct, mode, prec=300.0):
    return dict(molecule_id=mid, ms2_mzs=[100.0, 150.0, 200.0], ms2_normalized_intensities=[0.2, 1.0, 0.5],
                precursor_mz=prec, adduct=adduct, ionization_mode=mode, instrument_type='Orbitrap',
                collision_energy_ev=[30.0], collision_energy_orig='30', collision_energy_orig_units='eV')


TE = pd.DataFrame([
    row('m1', '[M+H]+', 'positive'), row('m1', '[M-H]-', 'negative'),          # covered: GLACIER input already
    row('m2', '[M+CH2O2-H]-', 'negative'), row('m2', '[M-2H2O+H]+', 'positive'),
    row('m2', '[M-H]-', 'positive'), row('m2', '[M+2H]2+', 'positive'),          # mode contradicts adduct / unknown
    row('m3', '[M+K]+', 'positive'),
    row('m4', '[M+ACN+H]+', 'positive'),                                         # nothing GLACIER can take
])
CANDS = {m: [f'C{m}', f'CC{m}'] for m in ('m1', 'm2', 'm3', 'm4')}


def gl_code():
    """The cell's main GLACIER run and the GL_EXTRA block (GL_ARGS ... FRAG)."""
    src = open(CELL, encoding='utf-8').read()
    return src[src.index('GL_ARGS = []'):src.index('FRAG = {}')]


def run_cell(monkeypatch, cfg, extra=None, is_rerun=False):
    if ICE_PKG not in sys.path:
        sys.path.insert(0, ICE_PKG)
    fuse = importlib.import_module('fuse')
    items = fuse.build_ice_input(TE, CANDS)
    calls = {'gl': [], 'extra': []}

    def run_gl(pkg, its, **kw):                  # = the runner: every input molecule, None where not covered
        calls['gl'].append(its)
        return {it['mid']: {c: (0.5 if it['spectra'] else None) for c in it['cands']} for it in its}

    def run_extra(pkg, its, ckpt, **kw):         # scores every molecule it is given, and m1 on top
        calls['extra'].append(dict(kw, items=its, ckpt=ckpt))
        return {m: {c: 0.9 for c in CANDS[m]} for m in [it['mid'] for it in its] + ['m1']} if extra is None else extra

    monkeypatch.setitem(sys.modules, 'gl_fuse', types.SimpleNamespace(run_gl=run_gl))
    monkeypatch.setattr(gl_extra, 'run', run_extra)
    ns = dict(CFG=cfg, items=items, items_native=items, IS_RERUN=is_rerun, WORK='/kaggle/working', te=TE,
              cands=CANDS, ice_fuse=fuse, ICE_PKG='/kaggle/input/casmi26-iceberg', FAILS=[], find=FILES.__getitem__,
              sha256=lambda p: '0' * 64, log=lambda *a: None, dump=lambda *a: None, os=os,
              sys=types.SimpleNamespace(path=[]), gc=types.SimpleNamespace(collect=lambda: 0),
              torch=types.SimpleNamespace(cuda=types.SimpleNamespace(empty_cache=lambda: None)))
    exec(gl_code(), ns)
    return calls, ns


@need_ice
def test_default_leaves_glacier_scores_alone(monkeypatch):
    calls, ns = run_cell(monkeypatch, load_cfg())
    assert not calls['extra'] and len(calls['gl']) == 1
    assert ns['GL_SCORES'] == {'m1': {'Cm1': 0.5, 'CCm1': 0.5}, 'm2': dict.fromkeys(CANDS['m2']),
                               'm3': dict.fromkeys(CANDS['m3']), 'm4': dict.fromkeys(CANDS['m4'])}


@need_ice
def test_gap_scores_only_molecules_without_glacier_input(monkeypatch):
    calls, ns = run_cell(monkeypatch, load_cfg(GL_EXTRA='gap'))
    (call,) = calls['extra']
    assert call['ckpt'] == CKPT and call['budget_s'] == 1500
    sent = {it['mid']: [(s['adduct'], s['mode']) for s in it['spectra']] for it in call['items']}
    assert sent == {'m2': [('[M+CHO2]-', 'negative'), ('[M-H4O2+H]+', 'positive')], 'm3': [('[M+K]+', 'positive')]}
    assert all(it['cands'] == CANDS[it['mid']] for it in call['items'])
    gl = ns['GL_SCORES']
    assert gl['m1'] == {'Cm1': 0.5, 'CCm1': 0.5}                 # covered molecule: the team's score, not ours
    assert gl['m2'] == {'Cm2': 0.9, 'CCm2': 0.9} and gl['m3'] == {'Cm3': 0.9, 'CCm3': 0.9}
    assert gl['m4'] == dict.fromkeys(CANDS['m4'])               # no spectrum GLACIER knows: stays unscored


@need_ice
def test_gap_failure_fails_commit_run_only(monkeypatch):
    with pytest.raises(RuntimeError, match='GL_EXTRA'):
        run_cell(monkeypatch, load_cfg(GL_EXTRA='gap'), extra={})
    _, ns = run_cell(monkeypatch, load_cfg(GL_EXTRA='gap'), extra={}, is_rerun=True)
    assert ns['GL_SCORES']['m2'] == dict.fromkeys(CANDS['m2'])   # hidden rerun: GLACIER scores unchanged


def test_merge_never_overwrites_a_glacier_score():
    gl = {'a': {'x': 0.1, 'y': None}, 'b': {'x': None}}
    out, n = gl_extra.merge(gl, {'a': {'x': 0.7}, 'b': {'x': 0.8}, 'c': {'x': 0.9}}, ['a', 'b'])
    assert n == 1 and out == {'a': {'x': 0.1, 'y': None}, 'b': {'x': 0.8}} and gl['b'] == {'x': None}


@pytest.mark.parametrize('adduct,mode,ok', [
    ('[M-H]-', 'negative', True), ('[M+CHO2]-', 'negative', True), ('[M+Cl]-', -1, True), ('[M-H2O-H]-', 'negative', True),
    ('[M+NH4]+', 'positive', True), ('[M-H4O2+H]+', 1, True), ('[M+K]+', 'positive', True),
    ('[M-H]-', 'positive', False), ('[M+H]+', 'negative', False), ('[M+CH2O2-H]-', 'negative', False),
    ('[M+2H]2+', 'positive', False), ('[M+H]+', None, False)])
def test_covered(adduct, mode, ok):
    assert gl_extra.covered({'adduct': adduct, 'mode': mode}) is ok


@need_gl
def test_patched_runner_plans_negative_and_other_adducts(monkeypatch):
    sys.path.insert(0, GL_PKG)
    gl_runner = importlib.import_module('gl_runner')
    monkeypatch.setattr(gl_runner, 'is_covered', gl_runner.is_covered)   # restored after the test
    sp = lambda ad, md, prec: dict(mz=[60.0, 95.0, 140.0], it=[0.3, 1.0, 0.6], prec=prec, adduct=ad, mode=md,
                                   instrument='Orbitrap', ce_ev=[30.0], ce_orig='30', ce_units='eV')
    mol = {'mid': 'x', 'cands': ['CCO'], 'spectra': [sp('[M-H]-', 'negative', 180.0), sp('[M+CHO2]-', 'negative', 226.0),
                                                       sp('[M+NH4]+', 'positive', 199.0), sp('[M-H]-', 'positive', 180.0)]}
    assert gl_runner.molecule_plan(mol) == []                   # the package as shipped: none of these
    gl_extra.patch(gl_runner)
    plan = gl_runner.molecule_plan(mol)
    assert [(p[2], p[3], p[4]) for p in plan] == [('[M-H]-', 'Orbitrap', 30.0), ('[M+CHO2]-', 'Orbitrap', 30.0),
                                                  ('[M+NH4]+', 'Orbitrap', 30.0)]


def build_sources(tmp_path, *sets):
    args = [sys.executable, os.path.join(SOL, 'tools', 'build_notebook.py'), '--user', 'u', '--out', str(tmp_path)]
    for s in sets:
        args += ['--set', s]
    subprocess.run(args, check=True, capture_output=True)
    return json.load(open(os.path.join(tmp_path, 'kernel-metadata.json')))['dataset_sources']


def test_build_attaches_weights_dataset_once(tmp_path):
    plain = build_sources(tmp_path / 'a', 'GL_LAM=1.0')
    assert build_sources(tmp_path / 'b', 'GL_EXTRA="gap"') == plain + ['ilkeryasin8/casmi26-fmadapt-glacier']
    assert build_sources(tmp_path / 'c', 'GL_EXTRA="gap"', 'GL_CKPT="x.pt"') == plain + ['ilkeryasin8/casmi26-fmadapt-glacier']
