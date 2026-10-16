"""Data-free tests of clean/res_build.py: sample selection, table layout / dtypes and the exact comparison (skipped without the upstream code)."""
import os, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'clean'))
import res_build as RB

V4CODE = os.path.join(os.environ.get('CASMI_DATA', 'data'), 'input', 'datasets', 'ahmedberatozer', 'casmi26-v4b-models', 'code')
SMI = ['CN', 'OC1OC(CO)C(O)C(O)C1Oc1ccc2c(c1)oc(-c1ccc(O)cc1)cc2=O', '[Na+]', 'not a smiles', 'c1ccccc1C(=O)O']
FOR = ['CH5N', 'C21H20O10', 'Na', None, 'C7H6O2']


def test_sample_idx_deterministic():
    a = RB.sample_idx(100, 10, 20, seed=0); b = RB.sample_idx(100, 10, 20, seed=0)
    assert np.array_equal(a, b) and len(a) == 30 and len(set(a.tolist())) == 30
    assert np.array_equal(a[:10], np.arange(10)) and (a[10:] >= 10).all() and np.all(np.diff(a[10:]) > 0)
    assert len(RB.sample_idx(5, 10, 10)) == 5


def _have_code():
    try:
        import rdkit, numba  # noqa: F401
    except ImportError:
        return False
    return os.path.isdir(os.path.join(V4CODE, 'fe_v4'))


def test_layout_and_selfcompare():
    if not _have_code():
        print('SKIP test_layout_and_selfcompare (no upstream code / rdkit)'); return
    RB.setup(V4CODE)
    t = RB.compute(V4CODE, np.array(SMI, object), np.array(FOR, object), True, workers=1, log=lambda *a: None)
    n = len(SMI)
    assert t['hash'].dtype == np.int64 and t['hash'].shape == (n, 8)
    assert t['num'].dtype == np.int16 and t['num'].shape == (n, 8)
    assert t['fvec'].dtype == np.int16 and t['fvec'].shape == (n, 10) and (t['fvec'][3] == -1).all()
    assert t['cap'].dtype == np.uint8 and t['cap'].shape == (n, 22)
    assert t['f1_off'].dtype == np.int64 and len(t['f1_off']) == n + 1 and t['f1_mass'].dtype == np.float32
    assert t['f1_off'][4] == t['f1_off'][3]                         # parse failure -> no fragments
    # == frag2._gen_frags depth-1 (the on-the-fly path for generated candidates)
    for j, s in enumerate(SMI):
        ref = RB._M['f2']._gen_frags(s)[1].astype(np.float32)
        assert ref.tobytes() == t['f1_mass'][t['f1_off'][j]:t['f1_off'][j + 1]].tobytes(), s
        hs, nums, _ = RB._M['as'].graph_record(s)
        assert np.array_equal(hs, t['hash'][j]) and np.array_equal(nums, t['num'][j])
    with tempfile.TemporaryDirectory() as d:
        RB.write_tables(d, 'pool', t); RB.write_tables(d, 'train', t)
        for f in RB.AS_FILES:
            assert os.path.exists(os.path.join(d, 'analog_struct', f'pool_{f}.npy'))
        for f in RB.F2_FILES:
            assert os.path.exists(os.path.join(d, 'frag2', f))
        idx = np.arange(1, n)
        sub = RB.compute(V4CODE, np.array(SMI, object)[idx], np.array(FOR, object)[idx], True, log=lambda *a: None)
        mism, _ = RB.compare(d, 'pool', idx, sub)
        assert all(v == 0 for v in mism.values()), mism
        sub['hash'][0, 0] += 1
        assert RB.compare(d, 'pool', idx, sub)[0]['hash'] == 1


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f(); print('ok', k)
