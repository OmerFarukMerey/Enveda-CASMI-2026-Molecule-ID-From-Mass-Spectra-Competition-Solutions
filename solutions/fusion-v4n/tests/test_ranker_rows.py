"""clean/ranker_rows.py: training features == what OurRanker scores at inference, PubChem list split, sampling, row reader.

Parity: on a synthetic molecule (engine features with every rank feature and its source, family features, joined rows last)
the rows' universe matrix restricted to the model's columns is exactly the matrix fs_pass.fs_score hands to the boosters
(the C0 cell 06 call), with and without joined rows. No competition data, no public package.
usage: python tests/test_ranker_rows.py   (or pytest)
"""
import inspect, os, re, sys, tempfile

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SOL, 'nb', 'embed')); sys.path.insert(0, os.path.join(SOL, 'clean'))
import numpy as np
import pandas as pd
import fs_pass
import ranker_infer
import ranker_rows as RR
import fit_ranker as FR

NAMES_X = ['lib_max', 'lib_max_rank', 'ap', 'ap_rank', 'fz', 'fz_rank', 'el_sum', 'el_rank', 'fr_int', 'fr_rank', 'sf_int', 'sf_rank',
           'mass_ppm', 'mass_ppm_rank', 'target_mass', 'fp_bits', 'fr_n', 'xs_max', 'xs_z', 'n_cand', 'is_gen']
NAMES_F = ['model_views__fzABD_gap', 'analog_struct__st_rank', 'frag2__grp_gap']


class RecBooster:
    def __init__(self):
        self.seen = []

    def predict(self, M, num_threads=1):
        self.seen.append(np.array(M, copy=True)); return M[:, 0].astype(np.float64) * 0.0 + np.arange(len(M))


def molecule(n=40, n_inj=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(NAMES_X))).astype(np.float32)
    X[:, NAMES_X.index('fz')] = np.round(X[:, NAMES_X.index('fz')], 1)          # ties, so that the tier order matters
    X[:, NAMES_X.index('lib_max')] = np.where(rng.random(n) < 0.5, 0.0, rng.random(n))
    F = rng.normal(size=(n, len(NAMES_F))).astype(np.float32)
    formulas = list(rng.choice(['C10H12O2', 'C9H8N2O', None], size=n))
    inj = np.zeros(n, bool); inj[n - n_inj:] = True if n_inj else False
    pcr = np.full(n, -1, np.int64); pcr[n - n_inj:] = np.arange(n_inj)
    return formulas, X, F, inj, pcr


def test_parity_with_fs_score():
    for n_inj in (6, 0):
        formulas, X, F, inj, pcr = molecule(n_inj=n_inj)
        U = RR.universe(NAMES_X, NAMES_F)
        M = RR.feature_matrix(formulas, X, F, NAMES_X, NAMES_F, inj, pcr)
        assert M.shape == (len(X), len(U)) and M.dtype == np.float32
        feats = FR.model_features(U)
        assert all(not f.startswith(('x__target_mass', 'x__fp_bits', 'x__fr_n', 'x__mass_ppm', 'x__xs_')) or f == 'x__mass_ppm_rank' for f in feats)
        B = RecBooster(); R = ranker_infer.OurRanker(feats, [B])
        for a_inj, a_pcr in ((inj, pcr), (None if not n_inj else inj, None if not n_inj else pcr)):
            B.seen.clear()
            fs_pass.fs_score(R, formulas, X, F, NAMES_X, NAMES_F, a_inj, a_pcr)
            got = B.seen[0]
            want = M[:, [U.index(f) for f in feats]]
            assert np.array_equal(got, want), 'training features differ from the inference matrix'
        r = RR.feature_matrix(formulas, X, F, NAMES_X, NAMES_F, inj, pcr, columns=feats)
        assert np.array_equal(r, M[:, [U.index(f) for f in feats]])


def test_universe_names():
    formulas, X, F, inj, pcr = molecule()
    E = ranker_infer.confidence_features(X, NAMES_X, formulas)
    assert list(E) == RR.EFEATS
    U = RR.universe(NAMES_X, NAMES_F)
    assert U[:len(NAMES_X)] == ['x__' + n for n in NAMES_X] and U[-5:] == ['j__' + n for n in ranker_infer.JFEATS]
    assert len(set(U)) == len(U)


def test_join_rank_features_put_joined_rows_last():
    formulas, X, F, inj, pcr = molecule(n=8, n_inj=2)
    X[:, NAMES_X.index('fz')] = 1.0                            # one big tie
    U = RR.universe(NAMES_X, NAMES_F)
    M = RR.feature_matrix(formulas, X, F, NAMES_X, NAMES_F, inj, pcr)
    r = M[:, U.index('x__fz_rank')]
    assert r[~inj].max() < r[inj].min() and np.allclose(r[~inj], r[~inj][0]) and np.allclose(r[inj], r[inj][0])
    assert np.array_equal(M[:, U.index('j__inj')], inj.astype(np.float32))
    assert np.allclose(M[inj, U.index('j__pcrank')], np.arange(2) / 50.0) and np.all(M[~inj, U.index('j__pcrank')] == -1)


def test_join_arrays():
    inj, pcr = RR.join_arrays(5, [dict(pc_rank=3), dict(pc_rank=7)])
    assert inj.tolist() == [False, False, False, True, True] and pcr.tolist() == [-1, -1, -1, 3, 7]
    inj, pcr = RR.join_arrays(3, [])
    assert not inj.any() and (pcr == -1).all()


def test_split_pc():
    smi = [f's{i}' for i in range(6)]; fz = [6.0, 5, 4, 3, 2, 1]; keys = ['K0', 'K1', 'ANS', 'K3', 'K4', 'K5']
    std, drop = RR.split_pc(smi, fz, keys, 'ANS', k=5)
    assert drop['pc_keys'] == ['K0', 'K1', 'ANS', 'K3', 'K4'] and drop['pc_fz'] == [6.0, 5, 4, 3, 2]
    assert std['pc_keys'] == ['K0', 'K1', 'K3', 'K4', 'K5'] and std['pc'] == ['s0', 's1', 's3', 's4', 's5']
    std, drop = RR.split_pc(smi, fz, ['A', 'B', 'C', 'D', 'E', 'F'], 'ANS', k=5)      # answer not listed: both = first k
    assert std == drop and len(std['pc']) == 5


def test_query_spectra_is_cell_06():
    src = open(os.path.join(SOL, 'nb', '06_base_lists.py'), encoding='utf-8').read()
    cell = src[src.index('spectra.append(dict('):src.index("ce_n=int(len(ce_arr)) if len(ce_arr) else 1))") + 40]
    mine = inspect.getsource(RR.query_spectra)
    norm = lambda s: re.sub(r'\s+', '', s)
    assert norm(cell) in norm(mine), 'query_spectra drifted from nb/06'
    df = pd.DataFrame(dict(ms2_mzs=[[100.0, 200.0]], ms2_normalized_intensities=[[1.0, 0.5]], ionization_mode=['negative'], adduct=['[M-H]-'],
                           precursor_mz=[250.0], collision_energy_ev=[[20.0, 40.0]]))
    s = RR.query_spectra(df)[0]
    assert s['mode'] == -1 and s['ce'] == 30.0 and s['ce_n'] == 2 and s['prec'] == 250.0


def _sample_inputs(tmp):
    split = pd.DataFrame(dict(sid=[0, 1, 2, 3, 4], inchikey14=list('ABCDE'), key=['KA', 'KB', 'KC', 'KD', 'KE'], fold=['hold', 'np', 'hold', 'hold', 'train']))
    st = pd.DataFrame(dict(sid=[0, 1, 2, 3, 4, 5], key=['KA', 'KB', 'KC', 'KD', 'KE', 'KA'], smiles=['C', 'CC', 'CCC', 'CCCC', 'CCCCC', 'C'],
                           formula=['CH4', 'C2H6', 'C3H8', 'C4H10', 'C5H12', 'CH4']))
    split.to_parquet(os.path.join(tmp, 'split.parquet')); st.to_parquet(os.path.join(tmp, 'structs.parquet'))
    rows = []
    for sid, lib, add, bpi, ppm in [(0, 0, '[M+H]+', 5e3, 1.0), (0, 0, '[M+H]+', 5e3, 1.0), (0, 1, '[M-H]-', 5e3, 0.0), (0, 1, '[2M+H]+', 5e3, 0.0),
                                    (1, 9, '[M+H]+', 2e3, 0.0), (1, 9, '[M+Na]+', np.nan, np.nan), (2, 3, '[M+H]+', 500.0, 0.0),
                                    (3, 2, '[M+H]+', 5e3, 25.0), (3, 2, '[M+K]+', 5e3, 2.0), (4, 0, '[M+H]+', 5e3, 0.0), (5, 4, '[M+H]+', 5e3, 0.0)]:
        rows.append(dict(sid=sid, lib=lib, adduct=add, base_peak_intensity=bpi, precursor_error_ppm=ppm, nm=100.0 + sid))
    meta = pd.DataFrame(rows)
    libs = np.array(['enveda-180' if l == 0 else f'lib{l}' for l in meta.lib], object)
    instr = np.array(['timsTOF' if l == 9 else 'Orbitrap' for l in meta.lib], object)
    return meta, libs, instr


def test_sample():
    tmp = tempfile.mkdtemp()
    meta, libs, instr = _sample_inputs(tmp)
    S = RR.sample(os.path.join(tmp, 'split.parquet'), os.path.join(tmp, 'structs.parquet'), meta, libs, instr, n_mol=10, seed=0)
    S2 = RR.sample(os.path.join(tmp, 'split.parquet'), os.path.join(tmp, 'structs.parquet'), meta, libs, instr, n_mol=10, seed=0)
    assert S.drop(columns='rows').equals(S2.drop(columns='rows')) and list(S.rows) == list(S2.rows), 'deterministic'
    assert S.fold.iloc[0] == 'np' and set(S.mol) == {'f0_0', 'f0_1', 'f0_3'}, 'np first; train fold, bpi < 1000 excluded'
    r = S.set_index('mol')
    assert r.loc['f0_1', 'query_lib'] == 'lib9' and not r.loc['f0_1', 'c1_ok']           # timsTOF library, no other library
    for m in r.index:
        q = np.asarray(r.loc[m, 'rows'])
        assert len(set(libs[q])) == 1 and all(meta.adduct.values[q] != '[2M+H]+') and 1 <= len(q) <= RR.SPEC_MAX
        assert all(~(np.abs(meta.precursor_error_ppm.values[q]) > RR.MAX_PPM_ERR))
    assert r.loc['f0_3', 'rows'] == [8], 'precursor error > 10 ppm excluded'
    assert r.loc['f0_0', 'c1_ok'], 'key KA has spectra in two libraries (and a tautomer twin sid 5)'
    S3 = RR.sample(os.path.join(tmp, 'split.parquet'), os.path.join(tmp, 'structs.parquet'), meta, libs, instr, n_mol=1, seed=0)
    assert list(S3.mol) == ['f0_1']
    ks = [RR.n_spectra(np.random.default_rng(s)) for s in range(4000)]
    assert min(ks) >= 1 and max(ks) <= 16 and abs(np.mean(ks) - 3.7) < 0.15 and np.median(ks) == 3 and 0.2 < np.mean(np.array(ks) == 1) < 0.34


def test_read_rows_order():
    import pyarrow as pa, pyarrow.parquet as pq
    tmp = tempfile.mkdtemp(); p = os.path.join(tmp, 't.parquet')
    n = 23
    df = pd.DataFrame(dict(ms2_mzs=[[float(i)] for i in range(n)], ms2_normalized_intensities=[[1.0]] * n, base_peak_intensity=np.arange(n) * 1.0,
                           adduct=['[M+H]+'] * n, ionization_mode=['positive'] * n, instrument_type=['x'] * n, precursor_mz=np.arange(n) + 0.5,
                           collision_energy_orig=['20'] * n, collision_energy_ev=[[20.0]] * n, collision_energy_orig_units=['eV'] * n))
    pq.write_table(pa.Table.from_pandas(df), p, row_group_size=5)
    want = [17, 3, 4, 22, 0, 9]
    out = RR.read_rows(p, np.array(want))
    assert out['_row'].tolist() == want and out.precursor_mz.tolist() == [w + 0.5 for w in want]


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
