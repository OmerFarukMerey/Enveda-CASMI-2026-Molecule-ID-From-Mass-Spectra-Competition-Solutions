"""C1a seen chain (scratch/c0/CONTRACT_C1A.md): gate routing in cell 06, whitelist + build metadata, rows of ranker_rows --mode seen.

Pinned without data: (1) cell 06 on the stub engine of tests/test_fs_pass.py: a molecule with library_max >= SEEN_GATE runs its ONE
engine pass with the seen network in the engine bank and the three model_views slots and is scored by the seen ranker, the others by
C0's engine and ranker; the join gate is unchanged; commit runs also run the other chain; SEEN_NET None keeps C0 (one pass, OUR_RK);
(2) clean_guard / build_notebook attach the two seen datasets only with SEEN_NET, refuse other slugs and SEEN_NET without CLEAN;
(3) ranker_rows sample in seen mode: every fold, keys with spectra in >= 2 libraries, C0 sampling untouched; (4) parity: the matrix
of a seen-mode row list (RR.molecule on a stub engine, joined and not joined) == the matrix cell 05's clean_score hands the seen
ranker's boosters for the same engine output; the PubChem probe uses --pc_ckpt's bank, not the engine bank.
usage: python tests/test_seen_chain.py   (or pytest)
"""
import ast, json, os, subprocess, sys, tempfile, types

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SOL, 'nb', 'embed')); sys.path.insert(0, os.path.join(SOL, 'clean')); sys.path.insert(0, os.path.join(SOL, 'tests'))
import numpy as np
import pandas as pd
import clean_guard as CG
import fs_pass
import pc_join
import ranker_infer
import ranker_rows as RR
import fit_ranker as FR
import test_fs_pass as T

SEEN_SET = {'u/casmi26-clean-fpnet-all', 'u/casmi26-clean-ranker-seen'}
SEEN_DEFS = '''
import types, ranker_infer
class _SeenRK:
    features = ['x__fz', 'x__fz_rank', 'fam__a', 'j__inj']
    boosters = [types.SimpleNamespace(predict=lambda M, num_threads=1: 1000.0 + M[:, 0] - M[:, 1])]
    matrix = ranker_infer.OurRanker.matrix; score = ranker_infer.OurRanker.score
SEEN_BANK = 'SEEN'; SEEN_VIEWS = ['seen_view']; SEEN_RK = _SeenRK()
'''
TAIL = "\nBASE['__chain__'] = CHAIN; BASE['__diag__'] = DIAG\n"


def cell05_defs():
    tree = ast.parse(open(os.path.join(SOL, 'nb', '05_v1_engine.py'), encoding='utf-8').read())
    branch = next(n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "CFG['CLEAN']")
    return '\n'.join(ast.unparse(n) for n in branch.body if isinstance(n, ast.FunctionDef))


def run06(rerun, validation=False, seen=True, gate=0.7):
    c = T.load_cfg(CLEAN=True, RANKER='ours', RANKER_LIB_GATE=None, FP_BANK='fold0', VALIDATION=validation,
                   SEEN_NET='casmi26-clean-fpnet-all/**/fpnet_own_all.pt' if seen else None, SEEN_RANKER_DS='casmi26-clean-ranker-seen',
                   SEEN_GATE=gate, PC_JOIN_MAX_LIB=0.7)
    base, fails, V, E, logs = T.run_cell(cell05_defs() + '\n' + (SEEN_DEFS if seen else '') + T.cell() + TAIL, c, rerun=rerun)
    return base.pop('__chain__'), base.pop('__diag__'), base, fails, V, E, logs


# ---------------------------------------------------------------------------------------------------------------- (1) routing
def test_gate_routing_rerun():
    chain, _, base, fails, V, E, logs = run06(rerun=True)
    want = {m: 'seen' if l >= 0.7 else 'c0' for m, l in T.LIB.items()}
    assert chain == want and set(want.values()) == {'seen', 'c0'}
    assert [c[0] for c in V.calls] == list(T.LIB), 'one engine pass per molecule'
    for mid, bank, banks, n_views in V.calls:
        if want[mid] == 'seen':
            assert (bank, banks, n_views) == ('SEEN', ('seen_view',), 3), (mid, bank, banks)
        else:
            assert (bank, banks, n_views) == ('PUB', ('fe_A', 'fe_B', 'fe_D'), 3), (mid, bank, banks)
    assert E.bank == 'PUB' and V.banks == ['fe_A', 'fe_B', 'fe_D'] and 'model_views' not in V.__dict__, 'engine restored'
    for m, (smis, keys, lib, scs, forms, pids) in base.items():
        assert smis and all(np.diff(scs) <= 0)
        assert (min(scs) > 900) == (want[m] == 'seen'), (m, scs[:3])         # the seen ranker scores 1000 + ..., OUR_RK stub below 2
        assert (-2 in pids) == (m != 'm2' and T.LIB[m] < 0.7), (m, pids)     # join gate unchanged: never joined at or above 0.7
    assert not fails and any('chains (SEEN_GATE 0.7): seen 2, c0 4' in l for l in logs), logs


def test_gate_value_and_validation_diag():
    chain, diag, base, fails, V, E, _ = run06(rerun=False, validation=True, gate=0.5)
    assert chain == {m: 'seen' if l >= 0.5 else 'c0' for m, l in T.LIB.items()} and len(V.calls) == len(T.LIB)
    assert {m: d['chain'] for m, d in diag.items()} == chain and all(d['lib0'] == T.LIB[m] for m, d in diag.items())
    assert (-2 in base['m3'][5]) and min(base['m3'][3]) > 900, 'm3 (0.65): seen chain AND joined (join gate 0.7 on the same lib_max)'


def test_commit_run_exercises_both_chains():
    chain, _, base, fails, V, E, logs = run06(rerun=False)
    calls = {}
    for mid, bank, banks, _n in V.calls:
        calls.setdefault(mid, []).append(bank)
    assert calls == {m: (['SEEN', 'PUB'] if l >= 0.7 else ['PUB', 'SEEN']) for m, l in T.LIB.items()}, calls
    assert all((min(b[3]) > 900) == (chain[m] == 'seen') for m, b in base.items()), 'the served list is the routed chain'
    assert any('other chain run as a check (commit runs): 6' in l for l in logs)


def test_flag_off_is_c0():
    chain, diag, base, fails, V, E, logs = run06(rerun=True, seen=False)
    assert chain == {} and len(V.calls) == len(T.LIB) and all(c[1] == 'PUB' for c in V.calls)
    assert all(max(b[3]) < 900 for b in base.values()) and not any('chains (' in l for l in logs)


# ---------------------------------------------------------------------------------------------------------------- (2) whitelist
def build(out, *args):
    return subprocess.run([sys.executable, os.path.join(SOL, 'tools', 'build_notebook.py'), '--user', 'u', '--slug', 's', '--out', out] + list(args),
                          capture_output=True, text=True)


def test_whitelist_seen_only_with_seen_net():
    c0 = set(CG.dataset_sources('u'))
    assert set(CG.dataset_sources('u', seen=True)) == c0 | SEEN_SET and not (c0 & SEEN_SET)
    with tempfile.TemporaryDirectory() as t:
        for d in CG.dataset_sources('ilkeryasin8', seen=True):
            os.makedirs(os.path.join(t, 'datasets', d))
        CG.check_inputs(t, whitelist=CG.whitelist(True))
        try:
            CG.check_inputs(t); ok = True
        except AssertionError as e:
            ok = False; assert 'casmi26-clean-fpnet-all' in str(e) and 'casmi26-clean-ranker-seen' in str(e)
        assert not ok, 'the C0 whitelist must refuse the seen datasets'


def test_c1a_preset_and_build():
    c0 = json.load(open(os.path.join(SOL, 'configs', 'c0-clean.json')))
    c1 = json.load(open(os.path.join(SOL, 'configs', 'c1a-clean.json')))
    extra = {k: v for k, v in c1.items() if k not in c0 or c0[k] != v}
    assert extra == dict(VERSION='c1a-clean', SEEN_NET='casmi26-clean-fpnet-all/**/fpnet_own_all.pt', SEEN_RANKER_DS='casmi26-clean-ranker-seen',
                         SEEN_GATE=0.7) and set(c0) <= set(c1)
    with tempfile.TemporaryDirectory() as t:
        r = build(t, '--config', os.path.join(SOL, 'configs', 'c1a-clean.json'))
        assert r.returncode == 0, r.stderr
        meta = json.load(open(os.path.join(t, 'kernel-metadata.json')))
        assert set(meta['dataset_sources']) == set(CG.dataset_sources('u', seen=True)) and len(meta['dataset_sources']) == len(CG.WHITELIST_SEEN)
        assert meta['enable_gpu'] is False and meta['competition_sources'] == [CG.COMPETITION]
    with tempfile.TemporaryDirectory() as t:
        assert build(t, '--config', os.path.join(SOL, 'configs', 'c0-clean.json')).returncode == 0
        assert not set(json.load(open(os.path.join(t, 'kernel-metadata.json')))['dataset_sources']) & SEEN_SET
    for bad in (['--config', os.path.join(SOL, 'configs', 'c1a-clean.json'), '--set', 'SEEN_RANKER_DS="casmi26-ours-ranker"'],
                ['--config', os.path.join(SOL, 'configs', 'c1a-clean.json'), '--set', 'SEEN_NET="casmi26-fpnet-full1/fpnet_full1.pt"'],
                ['--set', 'SEEN_NET="casmi26-clean-fpnet-all/**/fpnet_own_all.pt"']):
        with tempfile.TemporaryDirectory() as t:
            r = build(t, *bad)
            assert r.returncode != 0 and 'SEEN_' in r.stderr, (bad, r.stderr[-300:])


def test_cells_01_05_wiring():
    s1 = open(os.path.join(SOL, 'nb', '01_setup.py'), encoding='utf-8').read()
    assert "clean_guard.check_inputs(whitelist=clean_guard.whitelist(bool(CFG['SEEN_NET'])))" in s1
    assert "assert CFG['CLEAN'] or not CFG['SEEN_NET']" in s1
    s5 = open(os.path.join(SOL, 'nb', '05_v1_engine.py'), encoding='utf-8').read()
    blk = s5[s5.index("if CFG['SEEN_NET']:"):s5.index("if CFG['ADDUCT_TIE'] is not None:")]
    assert "find(CFG['SEEN_NET'])" in blk and 'fpnet.ModelBank([_seen]' in blk and 'fpnet6.ModelBank([_seen]' in blk
    assert "find(CFG['SEEN_RANKER_DS'] + '/**/features.json')" in blk


# ---------------------------------------------------------------------------------------------------------------- (3) sampling
def sample_inputs(tmp):
    split = pd.DataFrame(dict(sid=[0, 1, 2], inchikey14=list('ABC'), key=['KA', 'KB', 'KC'], fold=['hold', 'np', 'hold']))
    st = pd.DataFrame(dict(sid=[0, 1, 2, 3, 4, 5], key=['KA', 'KB', 'KC', 'KD', 'KE', 'KA'], smiles=['C', 'CC', 'CCC', 'CCCC', 'CCCCC', 'C'],
                           formula=['CH4', 'C2H6', 'C3H8', 'C4H10', 'C5H12', 'CH4']))
    split.to_parquet(os.path.join(tmp, 'split.parquet')); st.to_parquet(os.path.join(tmp, 'structs.parquet'))
    rows = []
    for sid, lib in [(0, 0), (0, 0), (5, 3),             # KA: two libraries (one via its twin sid 5), fold hold
                     (1, 9), (1, 2),                     # KB: two libraries, fold np
                     (2, 3), (2, 3), (2, 3),             # KC: three spectra, ONE library -> no class-1 view
                     (3, 1), (3, 4),                     # KD: outside the split (fold train), two libraries
                     (4, 0)]:                            # KE: one spectrum
        rows.append(dict(sid=sid, lib=lib, adduct='[M+H]+', base_peak_intensity=5e3, precursor_error_ppm=0.0, nm=100.0 + sid))
    meta = pd.DataFrame(rows)
    return meta, np.array([f'lib{l}' for l in meta.lib], object), np.array(['timsTOF' if l == 9 else 'Orbitrap' for l in meta.lib], object)


def test_sample_seen():
    tmp = tempfile.mkdtemp()
    meta, libs, instr = sample_inputs(tmp)
    args = (os.path.join(tmp, 'split.parquet'), os.path.join(tmp, 'structs.parquet'), meta, libs, instr)
    S = RR.sample(*args, n_mol=10, seed=0, mode='seen')
    S2 = RR.sample(*args, n_mol=10, seed=0, mode='seen')
    assert S.drop(columns='rows').equals(S2.drop(columns='rows')) and list(S.rows) == list(S2.rows), 'deterministic'
    assert S.mol.iloc[0] == 's_1' and set(S.mol) == {'s_0', 's_1', 's_3'}, list(S.mol)       # np first; KC (one library) and KE excluded
    assert dict(zip(S.mol, S.fold)) == {'s_0': 'hold', 's_1': 'np', 's_3': 'train'} and S.c1_ok.all()
    r = S.set_index('mol')
    assert r.loc['s_1', 'query_lib'] == 'lib9' and r.loc['s_1', 'rows'] == [3]                # timsTOF library first, as in C0
    C0 = RR.sample(*args, n_mol=10, seed=0)
    assert set(C0.mol) == {'f0_0', 'f0_1', 'f0_2'} and not C0.set_index('mol').loc['f0_2', 'c1_ok'], 'C0 mode: split folds, all views'
    assert list(RR.sample(*args, n_mol=1, seed=0, mode='seen').mol) == ['s_1']


# ---------------------------------------------------------------------------------------------------------------- (4) parity
NAMES_X = ['lib_max', 'lib_max_rank', 'ap', 'ap_rank', 'fz', 'fz_rank', 'el_sum', 'el_rank', 'fr_int', 'fr_rank', 'sf_int', 'sf_rank',
           'mass_ppm', 'mass_ppm_rank', 'target_mass', 'fp_bits', 'fr_n', 'xs_max', 'xs_z', 'n_cand', 'is_gen']
NAMES_F = ['model_views__fzABD_gap', 'analog_struct__st_rank', 'frag2__grp_gap']


class RecBooster:
    def __init__(self):
        self.seen = []

    def predict(self, M, num_threads=1):
        self.seen.append(np.array(M, copy=True)); return np.zeros(len(M))


class StubRowsV:
    """V1FE stand-in for ranker_rows.molecule: 9 pool rows (the answer among them) + the injected records last."""

    def __init__(self, E, lib):
        self.E, self.lib, self.calls = E, lib, []

    def run(self, spectra, target, exclude=None, drop_pid=-1):
        self.calls.append((self.E.bank, None if exclude is None else exclude.copy(), drop_pid))
        inj = list(self.E._pc_inject); self.E._pc_last = inj
        n = 9 + len(inj); rs = np.random.RandomState(n)
        X = rs.rand(n, len(NAMES_X)).astype(np.float32); X[:, NAMES_X.index('fz')] = np.round(X[:, NAMES_X.index('fz')], 1)
        F = rs.rand(n, len(NAMES_F)).astype(np.float32)
        keys = [f'K{i}' for i in range(9)] + [r['key'] for r in inj]; keys[2] = 'ANS'
        C = types.SimpleNamespace(pid=np.r_[np.arange(9), -np.ones(len(inj), int)], key=keys, formula=['C6H6O'] * n, smiles=list(keys))
        self.last = (C, X, F, list(NAMES_F), dict(lib_max=self.lib))
        return self.last


def stub_casmi():
    casmi = types.ModuleType('casmi'); eng = types.ModuleType('casmi.engine'); chem = types.ModuleType('casmi.chem'); frag = types.ModuleType('casmi.frag')
    eng.FEATURES = list(NAMES_X); chem.neutral_mass = lambda mz, ad: np.asarray(mz, float) - 1.007
    casmi.engine, casmi.chem, casmi.frag = eng, chem, frag
    probe = types.ModuleType('probe_core2'); probe.K = 100; probe._W = dict(pool_keys={'ANS'}); probe.banks = []
    probe.molecule_logits = lambda bank, spectra: probe.banks.append(bank) or 'Z'
    probe.probe_one = lambda a: ('m', [f's{i}' for i in range(6)], [6.0 - i for i in range(6)], ['P0', 'ANS', 'P2', 'P3', 'P4', 'P5'], {})
    return {'casmi': casmi, 'casmi.engine': eng, 'casmi.chem': chem, 'casmi.frag': frag, 'probe_core2': probe}


def test_rows_seen_parity_with_the_notebook_seen_chain():
    mods = stub_casmi(); saved = {k: sys.modules.get(k) for k in mods}
    saved_pj = (pc_join.library_max, pc_join.build_records)
    sys.modules.update(mods)
    try:
        for lib in (0.4, 0.9):                                   # below the join gate (joined, j__ live) and a served seen list
            E = types.SimpleNamespace(bank='ALLNET', _pc_inject=[], _pc_last=[])
            V = StubRowsV(E, lib)
            L = types.SimpleNamespace(sid=np.array([0, 0, 0, 1, -1]), struct_key=np.array(['ANS', 'K1'], object), lib=np.array([0, 3, 0, 0, 0]))
            RR.Worker.E, RR.Worker.V, RR.Worker.L, RR.Worker.PCB = E, V, L, 'FOLD0'
            RR.Worker.P = types.SimpleNamespace(key2pid={'ANS': 2}, bits=None); RR.Worker.setup_masks(L)
            pc_join.library_max = lambda E_, spectra, target, exclude=None, drop_pid=-1: lib
            pc_join.build_records = lambda smis, keys, chem, fragmod, bits, fz=None: [
                dict(key=k, smiles=s, pc_smiles=s, pc_rank=i, pc_fz=float(fz[i]), mass=200.0) for i, (s, k) in enumerate(zip(smis, keys))]
            mods['probe_core2'].banks.clear()
            sub = pd.DataFrame(dict(ms2_mzs=[np.array([50.0, 60.0])] * 2, ms2_normalized_intensities=[np.array([1.0, 0.5])] * 2,
                                    ionization_mode='positive', adduct='[M+H]+', precursor_mz=201.007, collision_energy_ev=[np.array([20.0]), None]))
            m = dict(mol='s_1', key='ANS', query_lib_ix=0, views=['c1'])
            mol, lists, blocks = RR.molecule((m, sub))
            assert [l['view'] for l in lists] == ['c1'] and not lists[0]['error'], lists
            assert len(V.calls) == 1 and V.calls[0][0] == 'ALLNET' and V.calls[0][2] == -1
            assert V.calls[0][1].tolist() == [True, False, True, False, False], 'c1: the answer key in the query library only'
            joined = lib < RR.JOIN_MAX_LIB
            assert mods['probe_core2'].banks == (['FOLD0'] if joined else []), 'probe with --pc_ckpt, only where the view joins'
            assert lists[0]['joined'] == joined and lists[0]['has_answer']
            b = blocks[0]; U = b['names']; feats = FR.model_features(U)
            assert feats[-5:] == ['j__' + n for n in ranker_infer.JFEATS]
            # the notebook: cell 05's clean_score with the seen ranker on the same engine output (E._pc_last as the run left it)
            C, X, F, names, info = V.last                       # the engine output the row list was built from
            inj = pc_join.injected_mask(E, C)
            g = dict(np=np, pc_join=pc_join, fs_pass=fs_pass, E=E, FEATURES=list(NAMES_X), OUR_RK=None)
            exec(cell05_defs(), g)
            B = RecBooster()
            g['clean_score'](C, X, F, names, inj, ranker_infer.OurRanker(feats, [B]))   # inj as cell 06 passes it (PC_JOIN_N > 0)
            want = b['M'][:, [U.index(f) for f in feats]]
            assert np.array_equal(B.seen[0], want), 'seen rows differ from what the seen chain scores'
            assert np.array_equal(b['inj'], inj) and bool(want[:, feats.index('j__inj')].any()) == joined
            assert b['y'].tolist() == [k == 'ANS' for k in C.key]
    finally:
        pc_join.library_max, pc_join.build_records = saved_pj
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_rows_cli_seen_mode_is_c1_only():
    src = open(os.path.join(SOL, 'clean', 'ranker_rows.py'), encoding='utf-8').read()
    assert "assert a.mode != 'seen' or views == ['c1']" in src and "('c1' if a.mode == 'seen' else ','.join(VIEWS))" in src
    assert RR.MODES == ('c0', 'seen')


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
