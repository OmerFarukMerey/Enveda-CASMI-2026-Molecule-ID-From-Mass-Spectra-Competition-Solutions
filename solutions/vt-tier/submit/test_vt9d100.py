"""Verify D100+FR edits only the VT cell and reproduces held-out replay on saved scores."""
import ast
import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import build_vt9own as build

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'solutions/vt-tier/harness'))
import replay_vt as replay


@pytest.fixture(scope='module')
def deployed():
    src = build.LAND / build.PUBLIC
    if not (src / 'kernel-metadata.json').is_file():
        pytest.skip('public vt9 notebook is not on disk')
    meta = json.loads((src / 'kernel-metadata.json').read_text())
    raw = (src / meta['code_file']).read_bytes()
    old, _ = build.patch_notebook(raw)
    new, _ = build.patch_notebook(raw, d100=True)
    assert len(new) < 1 << 20
    old, new = json.loads(old), json.loads(new)
    cells = [i for i, (a, b) in enumerate(zip(old['cells'], new['cells'], strict=True)) if a != b]
    index, = cells
    cell = new['cells'][index]['source']
    assert cell.startswith('# ===== VIRTUAL NATURAL-PRODUCT TIER')
    old['cells'][index]['source'] = cell
    assert old == new
    # Load the actual code object the notebook will use without launching any Kaggle IO.
    top = ast.parse(cell).body
    keep = [n for n in top if (isinstance(n, ast.FunctionDef) and n.name == '_vt_d100_merge')
            or (isinstance(n, ast.Assign) and n.targets[0].id in ('VT_RULE', 'VT_CFG', '_VT_FILES'))]
    ns = {'np': np, 'cell': cell}
    exec(compile(ast.Module(body=keep, type_ignores=[]), 'deployed VT', 'exec'), ns)
    core = SimpleNamespace()
    exec(base64.b64decode(ns['_VT_FILES']['vt_core.py']), core.__dict__)
    return ns, core


def test_deployed_d100_only_patches_vt_and_uses_full_prior(deployed):
    ns, _ = deployed
    cfg = ns['VT_CFG']
    assert cfg['K'] == cfg['NEURAL_K'] == 100
    assert cfg['LP'] == 'vt_lp_full.npy'
    assert [w for _, w in cfg['NEURAL']] == [0.125, 0.375]


def test_deployed_d100_matches_saved_parity_inputs(deployed):
    path = ROOT / 'scratch/vt-tier/vtonly-p1-v3/vh'
    if not (path / 'vt_d_wide.json').is_file():
        pytest.skip('fetch the saved D p1 v3 harness output first')
    ns, core = deployed
    run = replay.Run(path, keyfn=lambda s: s)
    wide = json.loads((path / 'vt_d_wide.json').read_text())
    cases = ('m_00e432', 'm_057c3b', 'm_08df29', 'm_2eafd0', 'm_f577e7', 'm_8dd844')
    for m in cases:
        row = wide[m]
        pipeline = run.tower[m]
        assert m in run.strat and ns['VT_RULE'] == run.rule
        tower = [s for s in pipeline.split(';') if s][:25]
        n = min(100, len(row['smiles']))
        record = {k: run.R[m][k] for k in ('fz_mean', 'fz_sd', 'tower_keys', 'tower_fz')}
        record.update({k: row[k][:n] for k in ('smiles', 'keys', 'fz', 'prior', 'pc', 's', 'nb')})
        record.update(d_nz=[s[:n] for s in row['nz']] if row['nw'] else [], d_nw=row['nw'])
        actual = ns['_vt_d100_merge'](tower, record, row['fr'][:n], core, ns['VT_RULE'])
        reference = replay.cell_list(m, pipeline, run, run.rule, replay.d_record(run.R[m], row, 100, True))
        assert ';'.join(actual) == reference, m
        if n >= 2:
            assert reference != replay.cell_list(m, pipeline, run, run.rule, replay.d_record(run.R[m], row, 100, False)), m


def test_deployed_d100_never_publishes_after_later_fr_error(deployed, tmp_path, monkeypatch):
    import os
    import pandas as pd
    import subprocess
    import time
    from types import ModuleType

    ns, core = deployed
    module = ModuleType('vt_core')
    module.__dict__.update(core.__dict__)
    monkeypatch.setitem(sys.modules, 'vt_core', module)
    monkeypatch.setattr(sys, 'path', list(sys.path))
    monkeypatch.setenv('KAGGLE_IS_COMPETITION_RERUN', '1')
    before = b'molecule_id,smiles\nm1,CCO\nm2,CC\n'
    out = tmp_path / 'submission.csv'
    out.write_bytes(before)
    pd.DataFrame({'molecule_id': ['m1', 'm2']}).to_parquet(tmp_path / 'test.parquet')
    record = dict(smiles=['C'], keys=['C'], fz=[1.], prior=[0.], s=[1.], pc=[0], nb=[0.],
                  n_window=1, fz_mean=0., fz_sd=1., tower_keys=['CCO'], tower_fz=[0.])
    calls = []

    def fr_score(ff, nets, specs, smiles, device):
        calls.append(specs)
        return [[1.]], 5, int(specs == 'second')

    def fake_runner(cmd, *, check, timeout):
        assert check and 0 < timeout <= 6000
        Path(cmd[8]).write_text(json.dumps(dict(m1=record, m2=record)))

    monkeypatch.setattr(subprocess, 'run', fake_runner)
    # Execute the actual scoring-rerun wrapper with small on-disk inputs and stubbed model IO.
    statements = ast.parse(ns['cell'].replace('/kaggle/working', str(tmp_path))).body
    stage = [n for n in statements if isinstance(n, ast.FunctionDef) and n.name not in {'_vt_find'}]
    g = dict(ns, os=os, sys=sys, pd=pd, time=time, json=json, subprocess=subprocess, base64=base64,
             traceback=SimpleNamespace(print_exc=lambda: None), COMP=tmp_path, VT_SMOKE_N=12,
             VT_CFG=dict(ns['VT_CFG'], LP=None, NEURAL=None), VT_RULE=dict(ns['VT_RULE'], strat=None),
             _vt_find=lambda name: str(tmp_path / name), _f3_specs=dict(m1='first', m2='second'),
             _f3_audit={'status': 'applied'}, _f3_ff=None, _f3_nets=[None], _f3_score_list=fr_score)
    exec(compile(ast.Module(body=[*stage, *statements[-2:]], type_ignores=[]), 'deployed VT overlay', 'exec'), g)
    assert calls == ['first', 'second']
    assert out.read_bytes() == before
