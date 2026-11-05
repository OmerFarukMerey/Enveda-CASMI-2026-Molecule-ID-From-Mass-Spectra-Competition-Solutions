"""Engine-2 rows driver (r0/eng2/rows*.py): regime masks, equivalence with a rebuilt index, schema, determinism and shard resume.

No competition data and no network: a synthetic library of seven structures (four C6H12O6 isomers share one candidate
window) in two libraries, and an in-memory random FPNet. Checks:
* the frozen modules equal the base notebook payload (when reference/midx/ is present);
* class-1 ('c1') hides only the truth's spectra in the query library, 'c1q' only the query spectra, class-2 all of the
  truth's spectra; the truth stays in the candidate list and the candidate lists are identical across regimes;
* the masked channels equal the frozen molecule_channels on an index rebuilt from scratch without the hidden rows;
* the assembled files have the public keys, dtypes and widths, pass the self-checks, and BUILD.json is written;
* two runs give identical shards; an existing shard is not recomputed, a missing one is rebuilt identically;
* --variant-suffix names the output folders n<N><suffix>[_c1q] with the same contents; a path-like suffix is refused;
* equiv.py arm / pair parsing, the evaluation-layout guard, the JSON paths next to --out and the paired cells.
usage: python -m pytest solutions/fusion-v4n/tests/test_r0_rows.py
"""
import json
import os
import sys
import types

import numpy as np
import pytest

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENG2 = os.path.join(SOL, 'r0', 'eng2')
sys.path.insert(0, ENG2)

import rows_frozen  # noqa: E402

STRUCTS = [  # key, smiles, neutral mass
    ('RIBOSE', 'OCC1OC(O)C(O)C1O', 150.05282),
    ('GLUCOSE', 'OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O', 180.06339),
    ('FRUCTOSE', 'OCC1(O)OCC(O)C(O)C1O', 180.06339),
    ('GALACTOSE', 'OC[C@H]1OC(O)[C@H](O)[C@H](O)[C@@H]1O', 180.06339),
    ('INOSITOL', 'OC1C(O)C(O)C(O)C(O)C1O', 180.06339),
    ('HEPTOSE', 'OCC(O)C(O)C(O)C(O)C(O)C=O', 210.07395),
    ('SUCROSE', 'OCC1OC(OC2(CO)OC(CO)C(O)C2O)C(O)C(O)C1O', 342.11621),
]
ROWS = [  # structure index, library, polarity
    (1, 'libA', 1), (1, 'libA', 1), (1, 'libA', -1), (1, 'libA', 1), (1, 'libB', 1),     # glucose: 4 in libA, 1 in libB
    (2, 'libA', 1), (2, 'libB', 1), (3, 'libB', 1), (4, 'libB', -1), (4, 'libA', 1),
    (0, 'libA', 1), (5, 'libB', 1), (6, 'libA', 1), (5, 'libA', -1),
]
PROTON = 1.007276


def test_frozen_equals_payload():
    nb = rows_frozen.reference_notebook()
    if nb is None:
        pytest.skip('reference/midx notebook not in this checkout')
    assert rows_frozen.verify(nb) == []


@pytest.fixture(scope='module')
def eng():
    import rows_engine as R
    return R


def synthetic(R):
    """(L, M, I, POOL) of the synthetic library; also installs POOL in casmi_engine."""
    rng = np.random.RandomState(0)
    base = {s: np.sort(rng.uniform(40, m - 5, 12)) for s, (_, _, m) in enumerate(STRUCTS)}
    mz, it, off, prec, nm, pol, rowp = [], [], [0], [], [], [], []
    for s, lib, p in ROWS:
        m = STRUCTS[s][2]
        a = base[s] + rng.normal(0, 0.002, 12)
        b = rng.uniform(0.1, 1.0, 12)
        b = b / b.max()
        mz.append(a.astype(np.float32)); it.append(b.astype(np.float32)); off.append(off[-1] + 12)
        prec.append(m + PROTON if p == 1 else m - PROTON); nm.append(m); pol.append(p); rowp.append(s)
    L = dict(off=np.array(off, np.int64), mz=np.concatenate(mz), it=np.concatenate(it), prec=np.array(prec),
             nm=np.array(nm), pol=np.array(pol, np.int8), tims=np.zeros(len(ROWS), bool), row_p=np.array(rowp, np.int64),
             ik=np.array([STRUCTS[s][0] for s, _, _ in ROWS], dtype=object))
    libs = ['libA', 'libB']
    M = dict(lib=np.array([libs.index(lb) for _, lb, _ in ROWS], np.int16), lib_names=libs,
             adduct=np.array([0 if p == 1 else 1 for _, _, p in ROWS], np.int16), adduct_names=['[M+H]+', '[M-H]-'],
             mode=np.array([1 if p == 1 else 0 for _, _, p in ROWS], np.int16), mode_names=['negative', 'positive'],
             instr=np.zeros(len(ROWS), np.int16), instr_names=['QTOF'],
             ce_null=np.zeros(len(ROWS), bool), ce_off=np.arange(len(ROWS) + 1, dtype=np.int64), ce_val=np.full(len(ROWS), 30.0))
    fp = np.packbits(rng.rand(len(STRUCTS), 6930) < 0.1, axis=1)
    POOL = dict(fp=fp, mass=np.array([m for _, _, m in STRUCTS]), keys=np.array([k for k, _, _ in STRUCTS], dtype=object),
                smiles=np.array([s for _, s, _ in STRUCTS], dtype=object))
    R.E.POOL = POOL
    I = R.E.build_index(L)
    return L, M, I, POOL


def rows_of(s, lib=None):
    return [i for i, (t, lb, _) in enumerate(ROWS) if t == s and (lib is None or lb == lib)]


GLU = 1
QUERY = rows_of(GLU, 'libA')[:2]          # rows 0, 1: the query spectra


def hidden(R, reg):
    return R.hidden_rows(reg, rows_of(GLU), rows_of(GLU, 'libA'), QUERY)


def test_hidden_rows_per_regime(eng):
    R = eng
    assert hidden(R, 'c2').tolist() == [0, 1, 2, 3, 4]
    assert hidden(R, 'c1').tolist() == [0, 1, 2, 3]
    assert hidden(R, 'c1q').tolist() == [0, 1]


def test_masked_index_crow(eng):
    R = eng
    L, M, I, POOL = synthetic(R)
    target = 180.06339
    window = {int(r) for r in I['lib_rows'] if abs(L['nm'][r] - target) <= target * 10e-6}
    for reg in ('c1', 'c1q', 'c2'):
        J = R.masked_index(L, I, target, GLU, hidden(R, reg))
        assert set(J['lib_rows'].tolist()) == window - set(hidden(R, reg).tolist())
    J = R.masked_index(L, I, target, GLU, hidden(R, 'c1'))
    assert 4 in J['lib_rows'] and 5 in J['lib_rows'] and 9 in J['lib_rows']   # truth's libB row, others' libA rows stay


def _channels_rebuilt(R, L, specs, precs, pols, target, hid):
    """Reference: the frozen molecule_channels on an index built from scratch without the hidden rows."""
    L2 = dict(L, row_p=np.where(np.isin(np.arange(len(ROWS)), hid), -1, L['row_p']))
    R.E.analog_search = R._FROZEN_ANALOG_SEARCH
    I2 = R.E.build_index(L2)
    return R.E.molecule_channels(L2, I2, specs, precs, pols, target)


@pytest.mark.parametrize('reg', ['c1', 'c1q', 'c2'])
def test_masked_channels_equal_rebuilt_index(eng, reg):
    R = eng
    L, M, I, POOL = synthetic(R)
    specs = [(L['mz'][L['off'][r]:L['off'][r + 1]], L['it'][L['off'][r]:L['off'][r + 1]]) for r in QUERY]
    precs, pols, target = L['prec'][QUERY], np.array([1.0, 1.0]), 180.06339
    for n in (2, 5):
        R.CFG.N_ANALOG = n
        ref = _channels_rebuilt(R, L, specs, precs, pols, target, hidden(R, reg))
        R.install(); R.clear_cache()
        got = R.E.molecule_channels(L, R.masked_index(L, I, target, GLU, hidden(R, reg)), specs, precs, pols, target)
        for a, b in zip(ref[0], got[0]):
            assert np.array_equal(a, b)
        assert ref[1] == got[1] and ref[2] == got[2]
    R.CFG.N_ANALOG = 80
    if reg == 'c2':
        assert GLU not in [p for p, _ in got[1]]
    else:
        assert GLU in [p for p, _ in got[1]]          # the truth's remaining spectra still act as an analog


def _te(R, L, M):
    return R.query_frame(L, M, QUERY, 0)


def test_recs_regimes(eng):
    R = eng
    L, M, I, POOL = synthetic(R)
    hid = {reg: hidden(R, reg) for reg in R.REGIMES}
    recs = R.molecule_recs(L, I, ([], [], 'cpu'), _te(R, L, M), GLU, hid, (2, 5))
    assert set(recs) == {(r, n) for r in R.REGIMES for n in (2, 5)}
    cand = recs[('c2', 2)]['cand']
    assert GLU in cand.tolist() and len(cand) == 4
    for r in recs.values():
        assert np.array_equal(r['cand'], cand)
    ti = cand.tolist().index(GLU)
    assert recs[('c2', 2)]['lib'][ti] == 0                      # class-2: no library spectrum of the truth
    assert recs[('c1', 2)]['lib'][ti] > 0                       # class-1: its libB spectrum stays
    assert recs[('c1q', 2)]['lib'][ti] >= recs[('c1', 2)]['lib'][ti]
    neg = np.arange(len(cand)) != ti
    for r in recs.values():                                     # other structures are untouched
        assert np.array_equal(r['lib'][neg], recs[('c2', 2)]['lib'][neg])
    assert len(recs[('c1', 2)]['ana']) == 2 and len(recs[('c1', 5)]['ana']) == 5


def test_null_collision_energy_becomes_25(eng):
    R = eng
    L, M, I, POOL = synthetic(R)
    M = dict(M, ce_null=M['ce_null'].copy())
    M['ce_null'][1] = True
    te = R.query_frame(L, M, QUERY, 0)
    assert te.collision_energy_ev.tolist() == [[30.0], [25.0]]
    assert R.query_frame(L, M, QUERY, 0, null_ce=None).collision_energy_ev.tolist()[1] is None
    assert R.E.parse_ce(te.collision_energy_ev.iloc[1]) == 25.0


# ---------------------------------------------------------------------------------------------------- end to end
class _Args(types.SimpleNamespace):
    pass


def _fake_nets(R):
    import torch
    import pv_fp
    torch.manual_seed(0)
    single = [pv_fp.FPNet(6930, d=8, layers=1).eval()]
    torch.manual_seed(1)
    merged = [pv_fp.FPNet(6930, d=8, layers=1).eval()]
    return lambda paths, dev='cpu': (single, merged, 6930)


def _setup(tmp, R):
    import rows_cache as C
    L, M, I, POOL = synthetic(R)
    cache = os.path.join(tmp, 'cache')
    C.save(cache, L, M, I, POOL, dict(train=dict(path='synthetic', sha256='0'), tables={}, engine_log=[], seconds=0.0))
    nets = os.path.join(tmp, 'nets')
    os.makedirs(nets, exist_ok=True)
    for n in ('fp_single_s2.pt', 'fp_merged_m1.pt'):
        open(os.path.join(nets, n), 'wb').close()

    def mol(qid, s, lib, rows, need31, need51, member):
        return dict(qid=qid, key=STRUCTS[s][0], qlib=lib, rule='test', rows=rows, qlib_rows=rows_of(s, lib),
                    truth_rows=rows_of(s), truth_p=s, target=STRUCTS[s][2], n_cand=4, need31=need31, need51=need51,
                    member=member)
    mols = [mol(0, 1, 'libA', QUERY, True, True, [['A', 0], ['np', 0]]),
            mol(1, 2, 'libA', [5], True, False, [['B', 0]]),
            mol(2, 4, 'libB', [8], False, True, [['gnps', 0]]),
            mol(3, 3, 'libB', [7], True, True, [['EVAL', 0]])]
    return cache, nets, mols


def _work(tmp, R, monkeypatch, name, cache, nets, mols):
    import rows
    work = os.path.join(tmp, name)
    os.makedirs(work, exist_ok=True)
    json.dump(dict(seed=0, cache=cache, cache_manifest_sha256='0', split={}, report={}, molecules=mols, seconds=0.0),
              open(os.path.join(work, 'queries.json'), 'w'))
    json.dump(dict(nets={}, split_compare=None, work_wall_s=0.0), open(os.path.join(work, 'config.json'), 'w'))
    monkeypatch.setattr(R, 'load_fp_models', _fake_nets(R))
    a = _Args(work=work, nets=nets, shard=0, n_analog=[2, 5], torch_threads=1, out=os.path.join(tmp, name + '_out'),
              variant_suffix='')
    rows.cmd_work(a)
    return a


def test_end_to_end_schema_determinism_resume(eng, tmp_path, monkeypatch):
    import rows
    R = eng
    tmp = str(tmp_path)
    cache, nets, mols = _setup(tmp, R)
    a1 = _work(tmp, R, monkeypatch, 'w1', cache, nets, mols)
    a2 = _work(tmp, R, monkeypatch, 'w2', cache, nets, mols)
    s1, s2 = rows.shard_path(a1.work, 0), rows.shard_path(a2.work, 0)
    z1, z2 = np.load(s1), np.load(s2)
    data = [f for f in z1.files if f.startswith('m')]
    assert data == [f for f in z2.files if f.startswith('m')]
    for f in data:
        assert np.array_equal(z1[f], z2[f]), f                  # deterministic
    # resume: an existing shard is kept as is, a deleted one is rebuilt identically, a stray tmp file is ignored
    t = os.path.getmtime(s1)
    rows.cmd_work(a1)
    assert os.path.getmtime(s1) == t
    os.remove(s1)
    open(s1[:-4] + '.tmp.npz', 'wb').close()
    with pytest.raises(SystemExit):
        rows.load_shards(a1.work, len(mols))
    rows.cmd_work(a1)
    z3 = np.load(s1)
    for f in data:
        assert np.array_equal(z1[f], z3[f]), f
    # assemble: public keys, dtypes and widths; self-checks pass; BUILD.json
    rows.cmd_assemble(a1)
    for sub in ('n2', 'n5', 'n2_c1q', 'n5_c1q'):
        d = os.path.join(a1.out, sub)
        b = json.load(open(os.path.join(d, 'BUILD.json')))
        assert b['passed'], b['failures']
        rk = np.load(os.path.join(d, 'rank_train.npz'), allow_pickle=False)
        assert sorted(rk.files) == ['G', 'M', 'X', 'Y']
        assert (rk['X'].dtype, rk['Y'].dtype, rk['M'].dtype, rk['G'].dtype) == (np.float32, np.float64, np.float64, np.int64)
        assert rk['X'].shape[1] == 31 and set(np.unique(rk['G'])) == {0, 1}
        assert np.any(rk['X'][:, 15:21] != 0)
        sm = np.load(os.path.join(d, 'sim_rank_rows_nofp.npz'), allow_pickle=False)
        assert sorted(sm.files) == ['G', 'Q', 'S', 'X', 'Y', 'blocks', 'sets']
        assert (sm['X'].dtype, sm['Y'].dtype, sm['S'].dtype, sm['G'].dtype, sm['Q'].dtype) == (np.float32, np.int8, np.int8, np.int32, np.int8)
        assert sm['X'].shape[1] == 51 and sm['blocks'].tolist() == ['base', 'libx', 'anapol', 'fragx']
        assert sm['blocks'].dtype == np.dtype('<U6') and sm['sets'].dtype == np.dtype('<U11')
        assert sm['G'].tolist() == sorted(sm['G'].tolist()) and set(sm['G'].tolist()) == {0, 1, 2, 3}
        assert np.all(sm['X'][:, list(range(15, 21)) + list(range(25, 31))] == 0)
        assert set(sm['Q'].tolist()) == {0, 1}
        ev = np.load(os.path.join(d, 'eval_rows.npz'), allow_pickle=False)
        assert ev['X31_c2'].shape[1] == 31 and ev['X51_c1'].shape[1] == 51 and ev['keys'].tolist() == ['GALACTOSE']


def test_load_fp_models_weights_only(eng, tmp_path):
    import torch
    import pv_fp
    net = pv_fp.FPNet(16, d=8, layers=1)
    for n in ('fp_single_s2.pt', 'fp_merged_m1.pt'):
        torch.save(dict(nbits=16, d=8, layers=1, model=net.state_dict()), os.path.join(str(tmp_path), n))
    paths = sorted(str(p) for p in tmp_path.glob('fp_*.pt'))
    single, merged, nbits = eng.load_fp_models(paths)
    assert (len(single), len(merged), nbits) == (1, 1, 16)


def test_self_checks_detect_errors():
    import rows_checks as K
    X = np.zeros((6, 51), np.float32)
    z = dict(X=X, Y=np.array([1, 0, 0, 1, 0, 0], np.int8), S=np.array([0, 0, 0, 1, 1, 1], np.int8),
             G=np.array([0, 0, 0, 1, 1, 1], np.int32))
    assert K.failures(K.check_rows('sim', z)) == []
    bad = dict(z, X=X.copy())
    bad['X'][3, 0] = 0.5                                        # class-2 truth with a library hit
    bad['X'][0, 15] = 1.0                                       # FP column set in the no-FP file
    names = {f.split(':')[0] for f in K.failures(K.check_rows('sim', bad))}
    assert {'class2_truth_lib_zero', 'fp_zero'} <= names
    two = dict(z, Y=np.array([1, 1, 0, 1, 0, 0], np.int8))
    assert 'one_positive' in {f.split(':')[0] for f in K.failures(K.check_rows('sim', two))}
    lastbit = dict(z, X=X.copy())
    lastbit['X'][1, 31], lastbit['X'][4, 31] = np.float32(0.6827362), np.float32(0.68273616)
    assert K.failures(K.check_rows('sim', lastbit)) == []


def test_variant_suffix_names_and_contents(eng, tmp_path, monkeypatch):
    import rows
    R = eng
    tmp = str(tmp_path)
    cache, nets, mols = _setup(tmp, R)
    a = _work(tmp, R, monkeypatch, 'w', cache, nets, mols)
    rows.cmd_assemble(a)
    own = _Args(**dict(vars(a), out=a.out, variant_suffix='_own'))
    rows.cmd_assemble(own)
    assert rows.variant_name(200, '', '') == 'n200' and rows.variant_name(200, '_own', '_c1q') == 'n200_own_c1q'
    for sub in ('n2', 'n5', 'n2_c1q', 'n5_c1q'):
        base = sub.split('_')[0]
        osub = base + '_own' + sub[len(base):]
        for f in ('rank_train.npz', 'sim_rank_rows_nofp.npz', 'eval_rows.npz'):
            z0 = np.load(os.path.join(a.out, sub, f), allow_pickle=False)
            z1 = np.load(os.path.join(a.out, osub, f), allow_pickle=False)
            assert z0.files == z1.files
            for k in z0.files:
                assert np.array_equal(z0[k], z1[k]), (osub, f, k)
        assert json.load(open(os.path.join(a.out, osub, 'BUILD.json')))['passed']
    with pytest.raises(SystemExit):
        rows.main(['assemble', '--variant-suffix', 'x/y', '--work', a.work, '--out', a.out])


def test_equiv_arms_pairs_layout_and_json_paths():
    import equiv
    assert equiv.parse_arm('n200') == ('n200', None)
    assert equiv.parse_arm('n200_own@n200_own') == ('n200_own', 'n200_own')
    for bad in ('n200@', '@n200', 'a@b@c', ''):
        with pytest.raises(SystemExit):
            equiv.parse_arm(bad)
    assert equiv.parse_pair('n200_own@n200_own:n200') == ('n200_own@n200_own', 'n200')
    for bad in ('n200', ':n200', 'n200:'):
        with pytest.raises(SystemExit):
            equiv.parse_pair(bad)
    # default output keeps the historical JSON names; another --out keeps its JSON beside it
    assert equiv.json_paths(os.path.join('rows', 'EQUIV.md')) == (os.path.join('rows', 'EQUIV_E6.json'),
                                                                  os.path.join('rows', 'EQUIV_verdict.json'))
    assert equiv.json_paths('/x/EQUIV_own.md') == ('/x/EQUIV_own_E6.json', '/x/EQUIV_own_verdict.json')
    ev = dict(Y=np.array([1, 0, 0, 1]), G=np.array([0, 0, 1, 1]), cand=np.array([5, 6, 7, 8]), truth_p=np.array([5, 8]),
              keys=np.array(['A', 'B']), X31_c1=np.zeros((4, 31), np.float32))
    other = dict(ev, X31_c1=np.ones((4, 31), np.float32))             # only feature values differ: accepted
    assert equiv.same_eval_layout(ev, other) == []
    assert equiv.same_eval_layout(ev, dict(other, cand=np.array([5, 6, 8, 7]))) == ['cand']
    assert equiv.same_eval_layout(ev, {k: v for k, v in other.items() if k != 'G'}) == ['G']
    # paired cells: y - x over the regimes given, the same rule as the vs-public table
    rng = np.random.default_rng(0)
    rr = {arm: {r: {k: (rng.random(50), None, None) for k in ('pv', 'ours', 'blend')} for r in ('c1', 'c2')} for arm in ('x', 'y')}
    cells, ok, within = equiv.paired_cells(rr, 'y', 'x', ('c1',))
    m, lo, hi = equiv.boot(rr['y']['c1']['blend'][0] - rr['x']['c1']['blend'][0])
    assert cells[2] == f'{m:+.4f} [{lo:+.4f}, {hi:+.4f}]' and ok == (m >= -0.01 and lo > -0.02) and within == (abs(m) <= 0.01)
    same = {'x': rr['x'], 'y': rr['x']}
    cells, ok, within = equiv.paired_cells(same, 'y', 'x', ('c1', 'c2'))
    assert cells[2] == '+0.0000 [+0.0000, +0.0000]' and ok and within
