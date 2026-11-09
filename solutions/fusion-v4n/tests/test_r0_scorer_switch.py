"""Switch `scorer` (r0/scorer_step.py, r0/scorer_blend.py): public identity, s80 and blend-s80 wiring, and the blend on toy scores.

No competition data and no network. Pinned: (1) with scorer=public (the default of r0a and r0b) the built notebook and
kernel metadata equal the build of a manifest that never had the switch, the s80 dataset, its artifacts or the
`scorer` conditions; (2) s80 leaves the #3 dataset of the preset unattached, attaches casmi26-r0-scorer-s80, re-pins
MODEL_PINS to our four files (two lines change: features.py and model.py are byte copies of the public ones) and inserts
no cell; (3) blend-s80 keeps the #3 bundle, attaches ours, inserts one cell right after base cell 9 (which defines the two
stage functions it wraps), with the #4 pins; (4) the dry-run guard passes for s80 and blend-s80; (5) the blend: z per
molecule with ddof 0 and clip +-5, 0.5 / 0.5, in the public scorer's units, public leader pinned (raised just above the
best other when the blend would pass it, also in float32), ranks 2.. in the blend's order, molecules not scored by both
kept, outsiders mapped with the final list's stats and not pinned; (6) the stage end to end with a stand-in run_stage,
and its failure path, which leaves the public file as written; (7) the generated cell's wrappers call the public stage
first and blend only when it succeeded.
usage: python tests/test_r0_scorer_switch.py   (or pytest)
"""
import ast
import copy
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SOL)
from r0 import build_r0 as B  # noqa: E402
from r0 import manifest as M  # noqa: E402
from r0 import patches as P  # noqa: E402
from r0 import scorer_blend as SB  # noqa: E402
from r0 import scorer_step as SS  # noqa: E402

MAN = {p: M.load(os.path.join(SOL, 'r0', f'manifest.{p}.json')) for p in ('r0a', 'r0b')}


def _strip_scorer(m):
    """The manifest as it was before the switch existed."""
    m = copy.deepcopy(m)
    m['datasets'] = [d for d in m['datasets'] if d['id'] != SS.DATASET]
    m['artifacts'] = [a for a in m['artifacts'] if a['dataset'] != SS.DATASET]
    m['switches'].pop(SS.SWITCH, None)
    for e in m['datasets'] + m['artifacts']:
        if SS.SWITCH in (e.get('when') or {}):
            del e['when'][SS.SWITCH]
            if not e['when']:
                del e['when']
    return m


def _with(m, value):
    return dict(copy.deepcopy(m), switches={**m['switches'], SS.SWITCH: value})


def _build(m):
    m = M.validate(M.select(m))
    base_nb, base_meta = B.load_base(m)
    cfg = B.src(base_nb['cells'][P.CONFIG_CELL])
    patches = P.manifest_patches(m) + P.switch_patches(m, cfg)
    nb, info = B.build(m, base_nb, base_meta, patches, guard=True, strict=False, inserts=tuple(SS.inserts(m)))
    return nb, B.kernel_metadata(m, base_meta, 'ilkeryasin8', 'x'), m, info


def _host(m):
    return next(a['dataset'] for a in m['artifacts'] if a['id'] == '#3-scorer-final-model')


def test_switch_values_and_defaults():
    assert M.SWITCHES[SS.SWITCH] == ('public', 's80', 'blend-s80') and M.SWITCH_DEFAULTS[SS.SWITCH] == 'public'
    for m in MAN.values():
        assert m['switches'][SS.SWITCH] == 'public'
        assert any(SS.SWITCH in p for p in M.problems(_with(m, 'both')))
        ds = next(d for d in m['datasets'] if d['id'] == SS.DATASET)
        assert ds['when'] == {SS.SWITCH: ['s80', 'blend-s80']} and not ds['planned'] and ds['uploaded']['version'] == 2
        assert next(d for d in m['datasets'] if d['id'] == _host(m))['when'] == {SS.SWITCH: ['public', 'blend-s80']}
        assert not M.problems(m)                     # the public and the s80 model_pins never meet in one build


def test_public_is_byte_identical_to_a_manifest_without_the_switch():
    for preset, m in MAN.items():
        nb, meta, ms, _ = _build(m)
        nb_old, meta_old, _, _ = _build(_strip_scorer(m))
        assert json.dumps(nb, indent=1, ensure_ascii=False) == json.dumps(nb_old, indent=1, ensure_ascii=False), preset
        assert meta == meta_old and SS.DATASET not in meta['dataset_sources']
        eff = P.effective_manifest(ms)
        assert SS.SWITCH not in eff['switches'] and not any(SS.SWITCH in (e.get('when') or {}) for e in eff['datasets'] + eff['artifacts'])
        assert eff == P.effective_manifest(_strip_scorer(ms))
        assert not any(c.get('id') == SS.CELL_ID for c in nb['cells'])


def test_s80_replaces_the_bundle_by_its_pins():
    for preset, m in MAN.items():
        nb, meta, ms, info = _build(_with(m, 's80'))
        assert _host(m) not in meta['dataset_sources'] and SS.DATASET in meta['dataset_sources']
        ids = {a['id'] for a in ms['artifacts'] if a['id'].startswith(('#3', '#4'))}
        assert ids == {'#3-s80-features', '#3-s80-model', '#3-s80-config', '#3-s80-final-model'}
        assert not any(c.get('id') == SS.CELL_ID for c in nb['cells'])
        if preset == 'r0a':                                   # r0b's other planned entries keep it non-strict
            M.validate(ms, strict=True)
        ours = {a['path'].rsplit('/', 1)[1]: a['sha256'] for a in ms['artifacts'] if a['id'].startswith('#3-s80-')}
        cell8 = next(B.src(c) for c in nb['cells'] if c['cell_type'] == 'code' and 'MODEL_PINS = {' in B.src(c))
        for name, sha in ours.items():
            assert f'"{name}": "{sha}"' in cell8
        outer8 = [p for p, _ in info['applied'] if p.scope == 'outer:8']
        assert sorted(p.why.split(': ')[1].split(' ->')[0] for p in outer8) == ['model_pins/config.json', 'model_pins/final_model.pt']


def test_blend_inserts_the_cell_after_the_stage_machinery():
    for preset, m in MAN.items():
        nb, meta, ms, info = _build(_with(m, 'blend-s80'))
        planned = next(d for d in m['datasets'] if d['id'] == _host(m))['planned']        # r0b: own s16 bundle, planned
        assert (_host(m) in meta['dataset_sources']) is not planned and SS.DATASET in meta['dataset_sources']
        assert not [p for p, _ in info['applied'] if p.scope == 'outer:8']           # #3 pins as today
        ids = [c.get('id') for c in nb['cells']]
        i = ids.index(SS.CELL_ID)
        prev = B.src(nb['cells'][i - 1])
        assert 'def score_final_lists():' in prev and 'def score_outside_candidates(needed):' in prev
        code = B.src(nb['cells'][i])
        ast.parse(code)
        pins = {a['path'].rsplit('/', 1)[1]: a['sha256'] for a in ms['artifacts'] if a['id'].startswith('#4-s80-')}
        assert len(pins) == 4 and f'S2_PINS = {json.dumps(pins, indent=1)}' in code
        assert "S2_PATTERN = 'casmi26-r0-scorer-s80/casmi_spectrum_model_r0_s80/final_model.pt'" in code
        assert SS.CELL_ID in B.src(nb['cells'][0])
    with tempfile.TemporaryDirectory() as d:                                   # with --validation: before the set's later cells
        assert B.main(['--preset', 'r0a', '--strict', '--switch', 'scorer=blend-s80', '--validation', 'mix', '--out', d,
                       '--slug', 'ilkeryasin8/casmi26-r0a-bs80-val']) == 0
        nb = json.load(open(os.path.join(d, 'casmi26-r0a-bs80-val.ipynb')))
        ids = [c.get('id') for c in nb['cells']]
        assert ids.index('r0-val-set') < ids.index(SS.CELL_ID) < ids.index('r0-val-t-parallax') < ids.index('r0-val-dump')


def test_dry_run_guard():
    from r0 import dryrun
    for v, want in (('s80', '#3-s80-final-model'), ('blend-s80', '#4-s80-final-model')):
        rep = dryrun.run('r0a', switches={SS.SWITCH: v})
        assert rep['ok'] and not rep['violations']
        res = {a['id']: a for a in rep['artifacts']}
        assert res[want]['resolved_dataset'] == SS.DATASET
        if v == 'blend-s80':
            assert res['#3-scorer-final-model']['resolved_dataset'] == 'sanpier/casmi-spectrum-model-v1'


def _z(x):
    x = np.asarray(x, float)
    return np.clip((x - x.mean()) / max(x.std(), 1e-6), -5, 5)


def test_z_and_blend_of_one_molecule():
    pub = np.array([3.0, 2.0, 1.5, 1.0, 0.0])
    ours = np.array([0.0, 1.0, 5.0, 4.0, 2.0])
    z, mean, sd = SB.s2_z(pub)
    assert np.allclose(z, (pub - pub.mean()) / pub.std(ddof=0)) and mean == pub.mean() and sd == pub.std(ddof=0)
    big = np.array([0.0] * 99 + [100.0])
    assert SB.s2_z(big)[0].max() == 5.0                              # clipped at +5 (unclipped 9.95)
    assert np.all(SB.s2_z(np.ones(4))[0] == 0)                       # sd floor: no division by zero
    b, lead, st = SB.s2_blend_molecule(pub, ours)
    assert lead == 0 and np.allclose(b, pub.mean() + pub.std() * (0.5 * _z(pub) + 0.5 * _z(ours)))
    assert st == dict(mp=pub.mean(), sp=pub.std(), mo=ours.mean(), so=ours.std())
    v = SB.s2_pin_leader(b, lead, np.float64)
    order = np.argsort(-v, kind='stable')
    assert order[0] == 0                                             # the public leader stays first ...
    blend = 0.5 * _z(pub) + 0.5 * _z(ours)
    assert list(order[1:]) == list(np.argsort(-blend[1:], kind='stable') + 1)    # ... the rest in the blend's order
    assert b[2] > b[0] and v[0] > v[2] and v[0] == np.nextafter(b[2], np.inf)    # raised just above the best other
    v32 = SB.s2_pin_leader(b, lead, np.float32)
    assert v32.dtype == np.float32 and v32[0] > np.delete(v32, 0).max()
    keep = SB.s2_pin_leader(np.array([5.0, 1.0, 2.0]), 0, np.float64)
    assert list(keep) == [5.0, 1.0, 2.0]                             # a leader already first is not touched
    o, lead2, _ = SB.s2_blend_molecule(np.array([2.5, -1.0]), np.array([9.0, 0.0]), stats=st)
    assert lead2 is None and np.allclose(o, st['mp'] + st['sp'] * (0.5 * np.clip((np.array([2.5, -1.0]) - st['mp']) / st['sp'], -5, 5)
                                                                     + 0.5 * np.clip((np.array([9.0, 0.0]) - st['mo']) / st['so'], -5, 5)))


def _frame(rows, dtype=np.float32):
    f = pd.DataFrame(rows, columns=['molecule_id', 'smiles', 'neural_score', 'neural_ok'])
    f['neural_score'] = f.neural_score.astype(dtype)
    f['neural_cos'] = np.arange(len(f), dtype=np.float32)
    return f


def test_blend_frames():
    pub = _frame([('m1', 'A', 3.0, True), ('m1', 'B', 2.99, True), ('m1', 'C', 1.0, True), ('m1', 'D', 0.0, True),
                  ('m2', 'E', 1.0, True), ('m2', 'F', 0.5, True), ('m2', 'H', 0.4, True),
                  ('m3', 'I', 0.0, False), ('m3', 'J', 0.0, False)])
    ours = _frame([('m1', 'A', 0.0, True), ('m1', 'B', 9.0, True), ('m1', 'C', 0.0, True), ('m1', 'D', 1.0, True),
                   ('m2', 'E', 0.2, True), ('m2', 'F', 0.0, True), ('m2', 'H', 0.9, True),
                   ('m3', 'I', 4.0, True), ('m3', 'J', 1.0, True)])
    out, stats, counts = SB.s2_blend_frames(pub, ours)
    assert counts == dict(molecules=3, blended=2, kept_public=1, no_final_stats=0, leader_raised=1, neural_order_changed=1, candidates=9)
    assert out.neural_score.dtype == np.float32 and list(out.columns) == list(pub.columns)
    s = out.neural_score.to_numpy()
    assert s[0] > s[1] > s[2] > s[3]                                 # m1: the blend puts B above A; A is raised past it
    assert s[0] == np.nextafter(s[1], np.float32(np.inf))
    assert s[4] > s[6] > s[5]                                        # m2: leader E kept; H (blend) now above F
    assert (s[7:] == 0).all()                                        # m3: not scored by the public scorer, kept
    assert (out.neural_cos == pub.neural_cos).all() and set(stats) == {'m1', 'm2'}
    o_pub = _frame([('m1', 'X', 10.0, True), ('m2', 'Y', 0.0, True), ('m4', 'Z', 1.0, True)])
    o_ours = _frame([('m1', 'X', 0.0, True), ('m2', 'Y', 0.0, True), ('m4', 'Z', 1.0, True)])
    oo, ostats, oc = SB.s2_blend_frames(o_pub, o_ours, stats)
    assert oc['blended'] == 2 and oc['no_final_stats'] == 1 and ostats == {}
    st = stats['m1']
    want = st['mp'] + st['sp'] * (0.5 * min((10 - st['mp']) / st['sp'], 5) + 0.5 * (0 - st['mo']) / st['so'])
    assert np.isclose(oo.neural_score[0], want, rtol=1e-6) and oo.neural_score[2] == 1.0   # not pinned; m4 kept
    bad = ours.copy()
    bad.loc[0, 'smiles'] = 'Q'
    try:
        SB.s2_blend_frames(pub, bad)
    except ValueError:
        pass
    else:
        raise AssertionError('misaligned outputs were blended')


def _toy_run(root):
    pub = _frame([('m1', 'A', 3.0, True), ('m1', 'B', 2.0, True), ('m1', 'C', 1.0, True)])
    pub.to_parquet(os.path.join(root, 'neural_candidate_features.parquet'), index=False)
    _frame([('m1', 'X', 2.5, True)]).to_parquet(os.path.join(root, 'outsider_neural_features.parquet'), index=False)
    return pub


def test_stage_end_to_end_and_failure():
    calls = []

    def run_stage(args, log, name):
        calls.append((os.path.basename(str(args[1])), args[2], os.path.basename(str(args[4])), os.path.basename(str(args[6])), name))
        src = 'neural_candidate_features.parquet' if 'final' in name else 'outsider_neural_features.parquet'
        f = pd.read_parquet(os.path.join(root, src))
        f['neural_score'] = f.neural_score[::-1].to_numpy() if len(f) > 1 else f.neural_score.to_numpy()
        f.to_parquet(args[6], index=False)
        return 1.0

    with tempfile.TemporaryDirectory() as root:
        pub = _toy_run(root)
        state = {'bundle': '/kaggle/input/x/casmi_spectrum_model_r0_s80'}
        rep = SB.s2_stage('final', run_stage, 'python', '/code', root, '/in', 'p', {'final_model.pt': 'h'}, state)
        assert rep['status'] == 'applied' and rep['blended'] == 1 and 'final_stats' in state
        assert calls[0] == ('neural_scores.py', state['bundle'], 'frozen_candidate_evidence.parquet',
                            'neural_candidate_features.s80.parquet', 'Neural scorer s80 · final lists')
        kept = pd.read_parquet(os.path.join(root, 'neural_candidate_features.public.parquet'))
        assert kept.equals(pub)
        new = pd.read_parquet(os.path.join(root, 'neural_candidate_features.parquet'))
        assert new.neural_score.to_numpy().argmax() == 0 and not new.equals(pub)
        rep2 = SB.s2_stage('outside', run_stage, 'python', '/code', root, '/in', 'p', {}, state)
        assert rep2['status'] == 'applied' and calls[1][2:4] == ('outsider_evidence.parquet', 'outsider_neural_features.s80.parquet')
        js = json.load(open(os.path.join(root, SB.S2_REPORT)))
        assert set(js['stages']) == {'final', 'outside'} and js['weight_public'] == 0.5 and js['clip'] == 5.0

    def failing(args, log, name):
        raise RuntimeError('exit 1')

    with tempfile.TemporaryDirectory() as root:
        pub = _toy_run(root)
        state = {'bundle': 'b'}
        rep = SB.s2_stage('final', failing, 'python', '/code', root, '/in', 'p', {}, state)
        assert rep['status'].startswith('FAILED') and 'final_stats' not in state
        assert pd.read_parquet(os.path.join(root, 'neural_candidate_features.parquet')).equals(pub)
        rep = SB.s2_stage('outside', failing, 'python', '/code', root, '/in', 'p', {}, state)
        assert rep['status'].startswith('skipped')                  # outsiders stay public with the final lists
    with tempfile.TemporaryDirectory() as root:                      # wrong pin: refused before any scoring
        d = os.path.join(root, 'in', 'casmi26-r0-scorer-s80', 'casmi_spectrum_model_r0_s80')
        os.makedirs(d)
        open(os.path.join(d, 'final_model.pt'), 'wb').write(b'w')
        assert SB.s2_find_bundle(os.path.join(root, 'in'), 'casmi26-r0-scorer-s80/casmi_spectrum_model_r0_s80/final_model.pt',
                                 {'final_model.pt': SB.s2_sha256(os.path.join(d, 'final_model.pt'))}) == d
        try:
            SB.s2_find_bundle(os.path.join(root, 'in'), 'casmi26-r0-scorer-s80/casmi_spectrum_model_r0_s80/final_model.pt',
                              {'final_model.pt': '0' * 64})
        except ValueError:
            pass
        else:
            raise AssertionError('a bundle with another sha256 was accepted')


def test_generated_cell_wraps_the_two_stages():
    m = M.select(_with(MAN['r0a'], 'blend-s80'))
    (after, cid, code, _), = SS.inserts(m)
    assert (after, cid) == (SS.AFTER_CELL, SS.CELL_ID)
    seen = []
    ns = dict(sys=sys, CODE='/code', ROOT='/root', INPUT='/in', run_stage=None,
              score_final_lists=lambda: seen.append('public final') or True,
              score_outside_candidates=lambda needed: seen.append(f'public outside {needed}') or False)
    exec(compile(code, SS.CELL_ID, 'exec'), ns)
    ns['s2_stage'] = lambda kind, *a: seen.append(f'blend {kind}')
    assert ns['score_final_lists']() is True and ns['score_outside_candidates'](True) is False
    assert seen == ['public final', 'blend final', 'public outside True']      # no blend after a failed public stage


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
