"""clean_engine.build (nb/embed/clean_engine.py) on stub casmi / fe_v4 packages: one checkpoint fills the bank and the three
model_views slots, families restricted, res_dir reaches analog_struct / frag2 before prepare(), library_filter subsets the
Library, and a blocker file (or code/fe_v4/res when res_dir is set) is refused before it is read.

No competition data, no public package: the stubs are written to a temporary folder.
usage: python tests/test_clean_engine.py   (or pytest)
"""
import os, sys, tempfile, textwrap

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SOL, 'nb', 'embed'))
import numpy as np
import clean_engine

STUB_NAMES = ('casmi', 'v1engine', 'fams', 'ctxlib')

FILES = {
    'casmi/__init__.py': '',
    'casmi/library.py': '''
        import numpy as np, pandas as pd
        class Library:
            def __init__(self, workdir='work', verbose=True):
                n = 6
                self.off = np.array([0, 2, 5, 5, 8, 9, 12], np.int64)
                self.mz = np.arange(12, dtype=np.float32); self.it = np.arange(12, dtype=np.float32) / 10
                self.meta = pd.DataFrame(dict(sid=[0, 0, 1, 1, 2, 2], lib=[0, 1, 0, 1, 0, 1], mode=[1, -1, 1, 1, -1, 1], instr=[0] * n,
                                              adduct_ix=[0] * n, precursor_mz=np.arange(n) + 100.0, n_clean=[2, 3, 0, 3, 1, 3]))
                self.struct_mass = np.array([100.0, 50.0, 75.0]); self.struct_key = np.array(['A', 'B', 'C'], object)
                self.sid = self.meta.sid.values.astype(np.int64); self.lib = self.meta.lib.values.astype(np.int8)
                self.mode = self.meta['mode'].values.astype(np.int8); self.instr = self.meta.instr.values.astype(np.int8)
                self.adduct_ix = self.meta.adduct_ix.values.astype(np.int16); self.prec = self.meta.precursor_mz.values
                self.n_clean = self.meta.n_clean.values.astype(np.int32); self.smass = self.struct_mass[self.sid]
                self.order = np.argsort(self.smass, kind='mergesort'); self.smass_sorted = self.smass[self.order]; self._rep = {}
    ''',
    'casmi/pool.py': '''
        class Pool:
            def __init__(self, workdir='work', verbose=True):
                self.workdir = workdir; self.bits = [1, 2, 3]
    ''',
    'casmi/engine.py': '''
        from dataclasses import dataclass
        FEATURES = ['fz']
        @dataclass
        class EngineCfg:
            generate: bool = False
        class Engine:
            def __init__(self, L, P, tfp, cfg, bank):
                self.L, self.pool, self.train_fp, self.cfg, self.bank = L, P, tfp, cfg, bank
    ''',
    'casmi/fpnet.py': '''
        class ModelBank:
            def __init__(self, paths, device='cpu'):
                for p in paths:
                    open(p, 'rb').close()
                self.paths = list(paths); self.device = device
    ''',
    'casmi/fpnet6.py': '''
        class ModelBank:
            def __init__(self, paths, device='cpu'):
                for p in paths:
                    open(p, 'rb').close()
                self.paths = list(paths)
    ''',
    'fe_v4/v1engine.py': '''
        import importlib, numpy as np
        from casmi import fpnet6
        class V1FE:
            def __init__(self, E1, model_paths, families, device='cuda'):
                self.E = E1
                self.banks = [fpnet6.ModelBank([p], device=device) for p in model_paths]
                self.families = list(families)
                self.mods = {f: importlib.import_module(f'fams.{f}') for f in self.families}
                for m in self.mods.values():
                    if hasattr(m, 'prepare'):
                        m.prepare(None)
            def model_views(self, prep):
                k = len(self.banks)
                return (np.ones((k, 4), np.float32), np.ones((k, 4), np.float32) * 2, np.ones((k, 4), np.float32) * 3,
                        np.ones((k, 4), np.float32) * 4, np.array([1.0], np.float32))
    ''',
    'fe_v4/fams/__init__.py': '',
    'fe_v4/fams/analog_struct.py': '''
        import os
        RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'res', 'analog_struct')
        SEEN = []
        def prepare(res):
            SEEN.append(RES); open(os.path.join(RES, 'pool_hash.npy'), 'rb').close()
    ''',
    'fe_v4/fams/frag2.py': '''
        import os
        RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'res', 'frag2')
        SEEN = []
        def prepare(res):
            SEEN.append(RES); open(os.path.join(RES, 'caps.txt')).close()
    ''',
    'fe_v4/fams/model_views.py': 'def prepare(res):\n    pass\n',
    'fe_v4/fams/fragnet.py': '''
        import os
        def prepare(res):
            open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'fe_B.pt'), 'rb').close()
    ''',
    'fe_v4/res/analog_struct/pool_hash.npy': 'upstream',
    'fe_v4/res/frag2/caps.txt': 'upstream',
    'fe_v4/fe_B.pt': 'weights',
}


def _setup():
    for n in list(sys.modules):
        if n.split('.')[0] in STUB_NAMES:
            del sys.modules[n]
    root = tempfile.mkdtemp()
    code = os.path.join(root, 'ds', 'code')
    for rel, src in FILES.items():
        p = os.path.join(code, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, 'w').write(textwrap.dedent(src))
    pool = os.path.join(root, 'pool'); os.makedirs(pool)
    for f in clean_engine.POOL_FILES:
        if f.endswith('.npy'):
            np.save(os.path.join(pool, f), np.zeros(3, np.uint8))
        else:
            open(os.path.join(pool, f), 'w').write('x')
    work = os.path.join(root, 'work'); os.makedirs(work)
    open(os.path.join(work, 'spec_meta.parquet'), 'w').write('stub')      # spectrum cache present: build_spec_cache is not called
    ours = os.path.join(root, 'ours_res')
    for f, fn in (('analog_struct', 'pool_hash.npy'), ('frag2', 'caps.txt')):
        os.makedirs(os.path.join(ours, f)); open(os.path.join(ours, f, fn), 'w').write('ours')
    ck = os.path.join(root, 'fpnet_fold0.pt'); open(ck, 'w').write('ck')
    return root, code, pool, work, ours, ck


def _teardown(code):
    for p in (os.path.join(code, 'fe_v4'), code):
        while p in sys.path:
            sys.path.remove(p)
    for n in list(sys.modules):
        if n.split('.')[0] in STUB_NAMES:
            del sys.modules[n]


def test_build_one_checkpoint_res_override():
    root, code, pool, work, ours, ck = _setup()
    try:
        E, V, L, P = clean_engine.build(code, os.path.dirname(code), pool, work, root, ck, res_dir=ours)
        assert E.bank.paths == [ck] and [b.paths for b in V.banks] == [[ck]], 'one checkpoint fills the bank and the views'
        assert E.cfg.generate is True
        assert V.families == list(clean_engine.FAMILIES_C0)
        import fams.analog_struct as A, fams.frag2 as F2
        assert A.SEEN == [os.path.join(ours, 'analog_struct')] and F2.SEEN == [os.path.join(ours, 'frag2')], 'RES set before prepare()'
        zs, es, zm, em, modes = V.model_views(None)
        assert zs.shape == (3, 4) and np.all(es == 2) and np.all(zm == 3) and np.all(em == 4), 'views repeated for A, B and D'
        assert not any('/fe_v4/res/' in p.replace(os.sep, '/') for p in E._clean['opened'])
        for f in clean_engine.POOL_FILES:
            assert os.path.islink(os.path.join(work, f))
        assert E._clean['res'] == {'analog_struct': os.path.join(ours, 'analog_struct'), 'frag2': os.path.join(ours, 'frag2')}
    finally:
        _teardown(code)


def test_upstream_res_when_no_res_dir():
    root, code, pool, work, ours, ck = _setup()
    try:
        E, V, L, P = clean_engine.build(code, os.path.dirname(code), pool, work, root, ck, families=('analog_struct',))
        import fams.analog_struct as A
        assert A.SEEN == [os.path.join(code, 'fe_v4', 'res', 'analog_struct')] and V.families == ['analog_struct']
        assert 'frag2' not in V.mods and 'fams.frag2' not in sys.modules, 'families restricted'
    finally:
        _teardown(code)


def test_blockers_refused():
    root, code, pool, work, ours, ck = _setup()
    try:
        try:
            clean_engine.build(code, os.path.dirname(code), pool, work, root, ck, families=('model_views', 'fragnet'), res_dir=ours)
            raise AssertionError('a family opening fe_B.pt must fail')
        except PermissionError as e:
            assert 'fe_B.pt' in str(e)
        _teardown(code); root, code, pool, work, ours, ck = _setup()
        bad = os.path.join(root, 'fe_A.pt'); open(bad, 'w').write('w')
        try:
            clean_engine.build(code, os.path.dirname(code), pool, work, root, bad, res_dir=ours)
            raise AssertionError('fe_A.pt as the checkpoint must fail')
        except PermissionError:
            pass
        _teardown(code); root, code, pool, work, ours, ck = _setup()
        orig = clean_engine.set_res
        clean_engine.set_res = lambda fams, res_dir: {}
        try:
            clean_engine.build(code, os.path.dirname(code), pool, work, root, ck, res_dir=ours)
            raise AssertionError('upstream fe_v4/res must be refused when res_dir is set')
        except PermissionError as e:
            assert 'denied folder' in str(e)
        finally:
            clean_engine.set_res = orig
    finally:
        _teardown(code)


def test_library_filter_and_subset():
    root, code, pool, work, ours, ck = _setup()
    try:
        keep_lib0 = lambda meta: meta[meta.lib == 0]
        E, V, L, P = clean_engine.build(code, os.path.dirname(code), pool, work, root, ck, families=(), library_filter=keep_lib0)
        from casmi.library import Library
        L0 = Library()
        idx = np.flatnonzero(L0.meta.lib.values == 0)
        assert len(L.sid) == len(idx) and np.all(L.lib == 0) and E._clean['n_spectra'] == len(idx)
        for j, i in enumerate(idx):
            assert np.array_equal(L.mz[L.off[j]:L.off[j + 1]], L0.mz[L0.off[i]:L0.off[i + 1]])
            assert np.array_equal(L.it[L.off[j]:L.off[j + 1]], L0.it[L0.off[i]:L0.off[i + 1]])
        assert np.array_equal(L.smass, L0.struct_mass[L.sid]) and np.all(np.diff(L.smass_sorted) >= 0) and L._rep == {}
        assert np.array_equal(L.prec, L0.prec[idx]) and np.array_equal(L.n_clean, L0.n_clean[idx])
    finally:
        _teardown(code)


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
