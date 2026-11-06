"""External-library promotion step (r0/xlib/promote.py, r0/xlib_step.py, switch xlib_promote): the rule on a toy library and list, identity of off builds, and the switch / artifact wiring.

No competition data and no network. Pinned: (1) the step's peak cleaning, cosine and adduct shifts equal
r0/xlib/measure.py and policy.py (the measurement rule); (2) the proposal is the best structure over pairs with n >= k,
same adduct, mass within 10 ppm + 1 mDa, ties to the smaller key; it is promoted only when its score clears t and the
chain's library match is below the gate; a listed proposal moves to rank 1, an unlisted one is inserted and rank 26
drops; (3) train keys come from the shipped table, unknown SMILES are keyed with the metric function; xlib_cell rewrites
submission.csv and writes xlib_promotions.json, end to end on toy files; (4) with xlib_promote=off (the default) the
built notebook equals the build of a manifest that never had the switch, dataset, artifacts or assembly record;
(5) strict / primary insert the cell right after base outer cell 15 (and before the validation dump), attach the
dataset and its `when` artifacts, and the dry-run guard passes.
usage: python tests/test_r0_xlib_step.py   (or pytest)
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
sys.path.insert(0, os.path.join(SOL, 'r0', 'xlib'))
import measure as MS  # noqa: E402
import policy as PO  # noqa: E402
import promote as PR  # noqa: E402
from r0 import build_r0 as B  # noqa: E402
from r0 import manifest as M  # noqa: E402
from r0 import patches as P  # noqa: E402
from r0 import xlib_step as XS  # noqa: E402

MAN_A = M.load(os.path.join(SOL, 'r0', 'manifest.r0a.json'))
CAFFEINE = 'Cn1cnc2c1c(=O)n(C)c(=O)n2C'
THEOBROMINE = 'Cn1cnc2c1c(=O)[nH]c(=O)n2C'
PARAXANTHINE = 'Cn1cnc2c1c(=O)n(C)c(=O)[nH]2'


def _rand_spec(rs, n, prec=400.0):
    mz = np.sort(rs.uniform(50, prec + 5, n))
    it = rs.uniform(0, 1, n) ** 3
    return mz, it


def test_cleaning_cosine_and_shifts_equal_the_measurement_rule():
    rs = np.random.RandomState(0)
    for _ in range(200):
        mz, it = _rand_spec(rs, rs.randint(0, 90))
        a, b = PR.xlib_prep(mz, it, 400.0), MS.prep(mz, it, 400.0)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    for _ in range(300):
        m1, i1 = PR.xlib_prep(*_rand_spec(rs, rs.randint(1, 60)), 400.0)
        m2 = np.sort(np.concatenate([m1[: len(m1) // 2] + rs.uniform(-0.012, 0.012, len(m1) // 2), rs.uniform(50, 398, 10)]))
        m2, i2 = PR.xlib_prep(m2, rs.uniform(0, 1, len(m2)), 400.0)
        s, n = PR.xlib_cosine(m1, i1, m2, i2)
        s0, n0 = MS._cosine_py(m1, i1, m2, i2)
        s1, n1 = MS.cosine(m1, i1, m2, i2)
        assert n == n0 == n1 and abs(s - s0) < 1e-12 and abs(s - s1) < 1e-12
    assert PR.XLIB_ADDUCT_SHIFT == PO.ADDUCT_SHIFT
    assert (PR.XLIB_MASS_PPM, PR.XLIB_MASS_DA, PR.XLIB_TOL, PR.XLIB_PREC_CUT, PR.XLIB_REL_MIN, PR.XLIB_TOP_PEAKS) == \
        (MS.MASS_PPM, MS.MASS_DA, MS.TOL, MS.PREC_CUT, MS.REL_MIN, MS.TOP_PEAKS)
    assert PR.XLIB_THRESHOLDS == {'strict': (0.96, 8), 'primary': (0.87, 6)} and PR.XLIB_CHAIN_GATE == 0.87


PEAKS = np.array([60.0, 75.0, 91.0, 105.0, 120.0, 133.0, 150.0, 163.0, 177.0, 190.0])
INT = np.array([0.2, 0.5, 1.0, 0.3, 0.8, 0.4, 0.6, 0.9, 0.25, 0.7])


def _toy_lib(mass=300.0):
    """Three structures: K_A matches the query exactly (10 peaks), K_B partly, K_C exactly but [M+Na]+."""
    rows = []
    def add(key, adduct, m, mz, it, rid):
        rows.append(dict(key=key, smiles=f'S_{key}', adduct=adduct, ionization_mode='positive', neutral_mass=m,
                         precursor_mz=m + PR.XLIB_ADDUCT_SHIFT[adduct], mz=mz, intensity=it / it.max(),
                         source='massbank', sublib='x', record_id=rid, licence='CC0', in_train=False))
    add('KA', '[M+H]+', mass, PEAKS.copy(), INT.copy(), 'r_a')
    half = INT.copy(); half[5:] = 0.01
    add('KB', '[M+H]+', mass + 0.0005, PEAKS.copy(), half, 'r_b')
    add('KC', '[M+Na]+', mass, PEAKS.copy(), INT.copy(), 'r_c')
    return pd.DataFrame(rows)


def _query(mid, adduct='[M+H]+', mass=300.0, peaks=PEAKS, it=INT):
    return dict(molecule_id=mid, adduct=adduct, precursor_mz=mass + PR.XLIB_ADDUCT_SHIFT[adduct],
                ms2_mzs=list(peaks), ms2_normalized_intensities=list(it))


def test_search_rule_on_a_toy_library():
    lib = _toy_lib()
    q = pd.DataFrame([_query('m1'), _query('m2', adduct='[M+Na]+'), _query('m3', mass=300.02),   # m3: outside the window
                      _query('m4', peaks=PEAKS[:5], it=INT[:5])])                                    # m4: only 5 peaks
    p = PR.xlib_search(q, lib, 8)
    assert p['m1']['key'] == 'KA' and abs(p['m1']['score'] - 1.0) < 1e-12 and p['m1']['n'] == 10 and p['m1']['row'] == 0
    assert p['m2']['key'] == 'KC'                       # same adduct only
    assert 'm3' not in p and 'm4' not in p              # mass window; n >= k
    p5 = PR.xlib_search(q, lib, 5)
    # five query peaks: KB (its other peaks at 1 % add little to its norm) scores above KA, so it is the proposal
    assert p5['m4']['key'] == 'KB' and p5['m4']['n'] == 5
    assert p5['m4']['score'] > PR.xlib_cosine(*PR.xlib_prep(PEAKS[:5], INT[:5], 301.0), lib.mz[0], lib.intensity[0])[0]
    # a tie between two structures goes to the smaller key
    tie = pd.concat([lib, lib.iloc[[0]].assign(key='K0', record_id='r_0')], ignore_index=True)
    assert PR.xlib_search(q.iloc[[0]], tie, 8)['m1']['key'] == 'K0'
    # best over the molecule's spectra: a second, weaker spectrum does not lower the score
    q2 = pd.DataFrame([_query('m1', it=INT[::-1].copy()), _query('m1')])
    assert abs(PR.xlib_search(q2, lib, 8)['m1']['score'] - 1.0) < 1e-12


def test_promotion_moves_inserts_and_respects_the_gate():
    key = {f'L{i}': f'K{i}' for i in range(30)} | {'S_KA': 'KA', 'X_KA': 'KA'}
    lists = {'a': [f'L{i}' for i in range(25)],                              # proposal unlisted, list full
             'b': [f'L{i}' for i in range(3)] + ['X_KA'] + [f'L{i}' for i in range(3, 10)],   # listed at rank 4
             'c': [f'L{i}' for i in range(25)],                              # library match of the chain at the gate
             'd': [f'L{i}' for i in range(25)],                              # score below t
             'e': ['X_KA', 'L1'],                                            # already rank 1
             'f': ['L1']}                                                    # no proposal
    props = {m: dict(key='KA', score=0.97, n=9, row=0) for m in 'abce'} | {'d': dict(key='KA', score=0.95, n=9, row=0)}
    lib_max = {'a': 0.5, 'b': 0.86999, 'c': 0.87, 'd': 0.1, 'e': 0.2}
    new, recs = PR.xlib_promote(lists, props, lib_max, 0.96, 0.87, key.get, {'KA': 'S_KA'})
    assert new['a'] == ['S_KA'] + [f'L{i}' for i in range(24)] and len(new['a']) == 25          # rank 26 dropped
    assert new['b'] == ['X_KA'] + [f'L{i}' for i in range(10)]                                  # moved, rest unchanged
    assert new['c'] == lists['c'] and new['d'] == lists['d'] and new['e'] == lists['e'] and new['f'] == lists['f']
    by = {r['molecule_id']: r for r in recs}
    assert set(by) == {'a', 'b', 'e'}
    assert by['a']['action'] == 'inserted' and by['a']['dropped'] == 'L24'
    assert by['b']['action'] == 'moved_from_rank_4' and by['e']['action'] == 'already_rank1'
    # a molecule without a chain value counts as 0 (the chain's own gate reads LIB_MAX.get(mid, 0.0))
    new, recs = PR.xlib_promote({'g': ['L1']}, {'g': dict(key='KA', score=0.99, n=9, row=0)}, {}, 0.96, 0.87, key.get, {'KA': 'S_KA'})
    assert new['g'] == ['S_KA', 'L1'] and recs[0]['lib'] is None


def test_train_keys_and_the_cell_end_to_end():
    calls = []
    keys, unknown = PR.xlib_train_keys(['a', 'b', 'c', 'a'], {'a': 'KA', 'b': 'KB'}, lambda s: calls.append(s) or 'KZ')
    assert keys == {'KA', 'KB', 'KZ'} and unknown == 1 and calls == ['c']
    kf = PR.xlib_metric_key_fn()
    kc, kt, kp = kf(CAFFEINE), kf(THEOBROMINE), kf(PARAXANTHINE)
    assert len({kc, kt, kp}) == 3 and kf('not a smiles') is None
    with tempfile.TemporaryDirectory() as d:
        inp, comp, root = (os.path.join(d, x) for x in ('input', 'comp', 'work'))
        lib_dir = os.path.join(inp, 'datasets', 'ilkeryasin8', 'casmi26-r0-xlib', 'xlib')
        for p in (lib_dir, comp, root):
            os.makedirs(p)
        lib = _toy_lib()
        lib['key'] = [kc, kt, kp]
        lib['smiles'] = [CAFFEINE, THEOBROMINE, PARAXANTHINE]
        lib.to_parquet(os.path.join(lib_dir, 'xlib_compact.parquet'), index=False)
        pd.DataFrame(dict(normalized_smiles=[THEOBROMINE], key=[kt])).to_parquet(os.path.join(lib_dir, 'train_keys.parquet'), index=False)
        # train copy: theobromine (in the table) and paraxanthine (keyed by the metric function): only caffeine is outside
        pd.DataFrame(dict(normalized_smiles=[THEOBROMINE, PARAXANTHINE, THEOBROMINE])).to_parquet(os.path.join(comp, 'train.parquet'), index=False)
        pd.DataFrame([_query('m1'), _query('m2', adduct='[M+Na]+'), _query('m3')]).to_parquet(os.path.join(comp, 'test.parquet'), index=False)
        ids = ['m1', 'm2', 'm3']
        lists = ['CCO;CCN', 'CCO', 'CCO;' + CAFFEINE]
        pd.DataFrame(dict(molecule_id=ids, smiles=lists)).to_csv(os.path.join(root, 'submission.csv'), index=False)
        rep = PR.xlib_cell(root, comp, inp, {'m1': 0.2, 'm2': 0.1, 'm3': 0.95}, ids, 'strict', PR.XLIB_CHAIN_GATE)
        out = pd.read_csv(os.path.join(root, 'submission.csv'), dtype=str)
        assert out.smiles.tolist() == [CAFFEINE + ';CCO;CCN', 'CCO', 'CCO;' + CAFFEINE]   # m2: only paraxanthine (train); m3: gate
        assert rep['outside_structures'] == 1 and rep['train_smiles_keyed_here'] == 1 and rep['promotions'] == 1
        js = json.load(open(os.path.join(root, 'xlib_promotions.json')))
        r = js['records'][0]
        assert (r['molecule_id'], r['key'], r['smiles'], r['source'], r['record_id'], r['licence'], r['lib']) == \
            ('m1', kc, CAFFEINE, 'massbank', 'r_a', 'CC0', 0.2) and r['n'] == 10


def _strip_xlib(m):
    """The manifest as it was before the switch existed."""
    m = copy.deepcopy(m)
    m['datasets'] = [d for d in m['datasets'] if d['id'] != XS.DATASET]
    m['artifacts'] = [a for a in m['artifacts'] if a['dataset'] != XS.DATASET]
    m['switches'].pop(XS.SWITCH, None)
    (m.get('assembled') or {}).pop(XS.DATASET, None)
    return m


def _build(m, inserts=()):
    m = M.validate(M.select(m))
    base_nb, base_meta = B.load_base(m)
    cfg = B.src(base_nb['cells'][P.CONFIG_CELL])
    patches = P.manifest_patches(m) + P.switch_patches(m, cfg)
    nb, _ = B.build(m, base_nb, base_meta, patches, guard=True, strict=False, inserts=tuple(XS.inserts(m)) + tuple(inserts))
    return nb, B.kernel_metadata(m, base_meta, 'ilkeryasin8', 'x'), m


def test_off_is_byte_identical_to_a_manifest_without_the_switch():
    assert M.switches(MAN_A)[XS.SWITCH] == 'off' and MAN_A['switches'][XS.SWITCH] == 'off'
    nb_off, meta_off, m_off = _build(MAN_A)
    nb_old, meta_old, _ = _build(_strip_xlib(MAN_A))
    assert json.dumps(nb_off, indent=1, ensure_ascii=False) == json.dumps(nb_old, indent=1, ensure_ascii=False)
    assert meta_off == meta_old and XS.DATASET not in meta_off['dataset_sources']
    eff = P.effective_manifest(m_off)
    assert XS.SWITCH not in eff['switches'] and XS.DATASET not in eff.get('assembled', {})
    assert not any(c.get('id') == XS.CELL_ID for c in nb_off['cells'])


def test_strict_and_primary_insert_the_cell_after_the_final_layer():
    base_nb, _ = B.load_base(MAN_A)
    assert B.src(base_nb['cells'][XS.AFTER_CELL]).startswith('LIB_MAX = {}')       # the MIDX final layer
    for mode, (t, k) in PR.XLIB_THRESHOLDS.items():
        m = dict(copy.deepcopy(MAN_A), switches={**MAN_A['switches'], XS.SWITCH: mode})
        nb, meta, ms = _build(m)
        ids = [c.get('id') for c in nb['cells']]
        i = ids.index(XS.CELL_ID)
        assert B.src(nb['cells'][i - 1]).startswith('LIB_MAX = {}')
        code = B.src(nb['cells'][i])
        ast.parse(code)
        assert f'XLIB_MODE = {mode!r}' in code and 'xlib_cell(ROOT, COMP, INPUT' in code and "globals().get('LIB_MAX')" in code
        assert XS.DATASET in meta['dataset_sources']
        assert {a['id'] for a in ms['artifacts'] if a['dataset'] == XS.DATASET} == {'#14-own-xlib-compact', '#14-own-xlib-train-keys'}
        eff = P.effective_manifest(ms)
        assert eff['switches'][XS.SWITCH] == mode and XS.DATASET in eff['assembled']
        assert 'VALIDATION BUILD' not in B.src(nb['cells'][0]) and XS.CELL_ID in B.src(nb['cells'][0])
    with tempfile.TemporaryDirectory() as d:                                   # with --validation: before the dump
        assert B.main(['--preset', 'r0a', '--switch', 'xlib_promote=strict', '--validation', 'mix', '--out', d]) == 0
        nb = json.load(open(os.path.join(d, 'casmi26-r0a-val.ipynb')))
        ids = [c.get('id') for c in nb['cells']]
        assert ids.index('r0-val-pre-midx') < ids.index(XS.CELL_ID) < ids.index('r0-val-dump')
        assert 'VALIDATION BUILD' in B.src(nb['cells'][0])


def test_when_lists_and_switch_values_are_validated():
    m = copy.deepcopy(MAN_A)
    m['switches'][XS.SWITCH] = 'loose'
    assert any('xlib_promote' in p for p in M.problems(m))
    m = copy.deepcopy(MAN_A)
    next(d for d in m['datasets'] if d['id'] == XS.DATASET)['when'] = {XS.SWITCH: ['strict', 'loose']}
    assert any('when must map' in p for p in M.problems(m))
    next(d for d in m['datasets'] if d['id'] == XS.DATASET)['when'] = {XS.SWITCH: []}
    assert any('when must map' in p for p in M.problems(m))
    for v, present in (('off', False), ('strict', True), ('primary', True)):
        s = M.select(dict(MAN_A, switches={**MAN_A['switches'], XS.SWITCH: v}))
        assert (XS.DATASET in {d['id'] for d in s['datasets']}) is present
        assert any(a['dataset'] == XS.DATASET for a in s['artifacts']) is present


def test_dry_run_guard_with_the_step():
    from r0 import dryrun
    for v in ('strict', 'primary'):
        rep = dryrun.run('r0a', switches={XS.SWITCH: v})
        assert rep['ok'] and not rep['violations']
        res = {a['id']: a for a in rep['artifacts']}
        assert res['#14-own-xlib-compact']['resolved_dataset'] == XS.DATASET
        assert res['#14-own-xlib-train-keys']['resolved_dataset'] == XS.DATASET


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
