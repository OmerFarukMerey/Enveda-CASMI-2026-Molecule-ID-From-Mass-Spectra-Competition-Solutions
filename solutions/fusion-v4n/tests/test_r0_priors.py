"""R0 prior builders (r0/priors/*.py): the recovered rules on small synthetic inputs, no competition data, no network.

Pinned: (1) v2pool_bits: bit selection by sample frequency in [lo, hi] with the author's seeded sample, packing of the
selected bits, and the raw 16,551-bit layout equal to clean/pool_build.py's independent featurizer; (2) pop_np_lotus:
knowledge columns from raw LOTUS / NPAtlas (distinct DOIs per ik14, outer union), NP bits and LOTUS counts for tier,
pool (standard | stored key | src >= 2) and supplements, cid 0 rows zeroed; (3) pop_synonyms: per-CID record counts and
float16 log1p, cid 0 / out of range -> 0; (4) pop_supplements: a zero-row store passes the frozen loader's checks and
constant columns are recognised; (5) pop_pool_popularity: the six MIDX columns from the arrays; (6) tier_check: the
02c filter (formula, isotope, multi-component, mass range, stereo strip) and the CID merge-join; (7) BUILD.json fields.
usage: python tests/test_r0_priors.py   (or pytest)
"""
import gzip, json, os, sys, tempfile

import numpy as np
import pandas as pd

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SOL, 'r0', 'priors'))
import _build  # noqa: E402
import pop_np_lotus as NL  # noqa: E402
import pop_pool_popularity as PP  # noqa: E402
import pop_supplements as SU  # noqa: E402
import pop_synonyms as SY  # noqa: E402
import tier_check as TC  # noqa: E402
import v2pool_bits as VB  # noqa: E402

SMILES = ['CCO', 'c1ccccc1', 'CC(=O)Oc1ccccc1C(=O)O', 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'OCC(O)CO', 'C1CCNCC1']


def _tmp():
    return tempfile.mkdtemp(prefix='r0priors_')


def test_raw_fp_layout_matches_pool_build():
    sys.path.insert(0, os.path.join(SOL, 'clean'))
    import pool_build as PB
    assert VB.FP_RAW == PB.FP_RAW == 16551
    for s in SMILES:
        a = VB.raw_fp(s); b = PB.record(s)[1]
        assert a.dtype == np.uint8 and a.shape == ((VB.FP_RAW + 7) // 8,)
        assert np.array_equal(a, b), s
    assert VB.raw_fp('not a smiles') is None


def test_select_bits_rule():
    rng = np.random.default_rng(3)
    n = 400
    bits = np.zeros((n, VB.FP_RAW), np.uint8)
    bits[:, 0] = 1                                   # frequency 1.0 -> dropped (> hi)
    bits[:2, 1] = 1                                  # 0.005 -> kept (lo inclusive)
    bits[:1, 2] = 1                                  # 0.0025 -> dropped
    bits[:, 3] = rng.random(n) < 0.5                 # ~0.5 -> kept
    bits[:398, 4] = 1                                # 0.995 -> kept (hi inclusive)
    packed = np.packbits(bits, axis=1)
    keep, freq = VB.select_bits(packed, sample=200000)     # sample > n: every row, order irrelevant
    assert keep.dtype == np.int32 and list(keep) == [1, 3, 4]
    assert freq[0] == 1.0 and abs(freq[1] - 0.005) < 1e-12
    sel = VB.pack_selected(packed, keep)
    assert sel.shape == (n, 1)
    assert np.array_equal(np.unpackbits(sel, axis=1)[:, :3], bits[:, [1, 3, 4]])
    # sample < n: the author's draw default_rng(0).choice(n, sample, replace=False)
    k2, f2 = VB.select_bits(packed, sample=100)
    idx = np.random.default_rng(0).choice(n, 100, replace=False)
    assert np.allclose(f2, bits[idx].mean(0))


def _knowledge_raw(d):
    lot = pd.DataFrame({'structure_inchikey': ['AAAAAAAAAAAAAA-XXXX', 'AAAAAAAAAAAAAA-YYYY', 'BBBBBBBBBBBBBB-XXXX', None],
                        'reference_doi': ['d1', 'd2', 'd1', 'd9']})
    lp = os.path.join(d, 'lotus.csv.gz')
    with gzip.open(lp, 'wt') as f:
        lot.to_csv(f, index=False)
    npa = pd.DataFrame({'compound_inchikey': ['BBBBBBBBBBBBBB-ZZZZ', 'CCCCCCCCCCCCCC-ZZZZ', None]})
    npp = os.path.join(d, 'npatlas.tsv'); npa.to_csv(npp, sep='\t', index=False)
    return lp, npp


def test_knowledge_from_raw():
    d = _tmp(); lp, npp = _knowledge_raw(d)
    T = NL.knowledge_from_raw(lp, npp)
    assert list(T.ik14) == ['AAAAAAAAAAAAAA', 'BBBBBBBBBBBBBB', 'CCCCCCCCCCCCCC']
    assert list(T.in_lotus) == [True, True, False] and list(T.in_npatlas) == [False, True, True]
    assert list(T.n_references.fillna(0).astype(int)) == [2, 1, 0]
    kp = os.path.join(d, 'kt.parquet'); T.to_parquet(kp)
    assert NL.compare_knowledge(T, kp) == dict(published_rows=3, raw_rows=3, same_key_set=True, in_lotus_equal=True,
                                               in_npatlas_equal=True, n_references_equal=True)


def test_np_bits_and_lotus_refs():
    from rdkit import Chem
    d = _tmp(); lp, npp = _knowledge_raw(d)
    T = NL.knowledge_from_raw(lp, npp)
    eth = Chem.MolToInchiKey(Chem.MolFromSmiles('CCO'))[:14]
    benz = Chem.MolToInchiKey(Chem.MolFromSmiles('c1ccccc1'))[:14]
    T = pd.concat([T, pd.DataFrame({'ik14': [benz], 'in_lotus': [True], 'in_npatlas': [False],
                                    'n_references': pd.array([7], 'Int32')})], ignore_index=True)
    # pool: row 0 COCONUT (src 2) ethanol, row 1 train benzene stored under a different scorer key, row 2 stored key in NPAtlas
    pm = pd.DataFrame({'key': ['ZZZZZZZZZZZZZZ', 'YYYYYYYYYYYYYY', 'CCCCCCCCCCCCCC'], 'smiles': ['CCO', 'c1ccccc1', 'OCC(O)CO'],
                       'src': np.array([2, 1, 1], np.int8)})
    pmp = os.path.join(d, 'pool_meta.parquet'); pm.to_parquet(pmp)
    pc_ik = np.array([eth.encode(), b'BBBBBBBBBBBBBB', b'AAAAAAAAAAAAAA', b'AAAAAAAAAAAAAA', b''], 'S14')
    pc_cid = np.array([1, 2, 3, 0, 0], np.int32)
    out, st = NL.build(None, pmp, {'pc': (pc_ik, pc_cid), 'delta_pc': (np.array([benz.encode()], 'S14'), None),
                                   'growth_pc': (np.zeros(0, 'S14'), None)}, workers=1, T=T)
    assert st['coconut_keys'] == 1
    assert list(out['pc_np']) == [1, 6, 2, 0, 0]                # COCONUT; LOTUS+NPAtlas; LOTUS; cid 0; empty key
    assert list(out['pc_lotus_refs']) == [0, 1, 2, 0, 0] and out['pc_lotus_refs'].dtype == np.uint16
    assert list(out['pool_np']) == [1, 2, 4]                     # src>=2; LOTUS via standard key; NPAtlas via stored key
    assert list(out['pool_lotus_refs']) == [0, 0, 0]             # counts follow the stored key only
    assert list(out['delta_pc_np']) == [2] and list(out['delta_pc_lotus_refs']) == [7]
    assert out['delta_pc_lotus_refs'].dtype == np.uint32 and len(out['growth_pc_np']) == 0


def test_synonym_counts():
    d = _tmp(); p = os.path.join(d, 'syn.gz')
    with gzip.open(p, 'wt') as f:
        f.write('1\tethanol\n1\talcohol\n1\tEtOH\n3\tbenzene\n')
    counts, n = SY.count_records(p, chunk=2)
    assert n == 4 and list(counts) == [0, 3, 0, 1]
    v = SY.lsyn(np.array([0, 1, 2, 3, 99]), counts)
    assert v.dtype == np.float16
    assert list(v) == list(np.log1p(np.array([0, 3, 0, 1, 0], np.float64)).astype(np.float16))


def test_empty_store_passes_frozen_checks():
    d = _tmp(); paths = SU.empty_store(d, 'growth_pc')
    assert SU.load_like_pipeline(d, 'growth_pc') == 0
    assert set(SU.LOADED) <= {k.split('growth_pc_')[1] for k in paths}
    np.save(os.path.join(d, 'delta_pc_src_mask.npy'), np.zeros(5, np.uint16))
    np.save(os.path.join(d, 'delta_pc_src_observed.npy'), np.array([0, 1], np.uint8))
    c = SU.check_constants(d)
    assert c['delta_pc_src_mask']['equals_np_zeros'] and not c['delta_pc_src_observed']['equals_np_zeros']
    assert c['growth_pc_src_mask']['rows'] == 0
    # a misaligned store must fail the same way the pipeline would
    np.save(os.path.join(d, 'growth_pc_np.npy'), np.zeros(1, np.uint8))
    try:
        SU.load_like_pipeline(d, 'growth_pc'); raise AssertionError('misaligned store accepted')
    except AssertionError as e:
        assert 'row alignment' in str(e)


def test_pool_popularity_columns():
    df = PP.columns(np.array(['K1', 'K2']), np.array([0.6931, 1.0986], np.float16), np.array([0.0, 2.3], np.float16),
                    np.array([3, 4], np.uint8), np.array([1 | 4, 256], np.uint16))
    assert list(df.columns) == PP.COLS
    ls = np.float16(1.0986).astype(np.float64) + np.float16(2.3).astype(np.float64)
    assert df['pop'].tolist() == [round(float(np.float16(0.6931)), 3), round(ls, 3)]
    assert df.src_spectral_library.tolist() == [1, 0] and df.src_natural_product.tolist() == [1, 0]
    assert df.np_coconut.tolist() == [1, 0] and df.np_lotus.tolist() == [1, 0]


def test_tier_filter_and_join():
    assert TC.formula_ok('C8H10N4O2') and TC.formula_ok('C2HCl3') and TC.formula_ok('CHBrClF')
    assert not TC.formula_ok('H2O') and not TC.formula_ok('C5H12N+') and not TC.formula_ok('C6H5Na') \
        and not TC.formula_ok('C10H9BO2')
    assert TC.smiles_ok('C[C@H](N)C(=O)O') and not TC.smiles_ok('CC.O') and not TC.smiles_ok('[13CH4]')
    assert TC.strip('C[C@@H](/C=C/C)O') == 'C[CH](C=CC)O'
    mass = iter(['1\tC2H6O\t46.04\n', '2\tC9H8O4\t180.042\n', '3\tC10H14N+\t148.11\n', '4\tC6H12O6\t180.063\n',
                 '5\tC9H8O4\t180.042\n', '7\tC8H10N4O2\t194.08\n'])
    smi = iter(['2\tCC(=O)Oc1ccccc1C(=O)O\n', '3\tC[N+]\n', '4\tOC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O\n', '5\tC.C\n',
                '6\tCC\n', '7\tCn1cnc2c1c(=O)n(C)c(=O)n2C\n'])
    m, c, got = TC.scan(mass, smi, want={4})
    assert list(c) == [2, 4, 7] and list(m) == [180.042, 180.063, 194.08]
    assert got == {4: ('OC[CH]1OC(O)[CH](O)[CH](O)[CH]1O', 180.063)}
    r = TC.multiset_compare(np.array([1.0, 2.0, 2.0, 5.0]), np.array([1.0, 2.0, 3.0]))
    assert r == dict(local_rows=4, tier_rows=3, rows_in_both=2, only_local=2, only_tier=1)


def test_build_json():
    d = _tmp(); p = os.path.join(d, 'x.npy'); np.save(p, np.arange(3))
    rec = _build.write_build(d, os.path.join(SOL, 'r0', 'priors', 'v2pool_bits.py'), {'a': 1}, {'in': p}, {'out': p},
                             {'ok': True}, 0.0)
    j = json.load(open(os.path.join(d, 'BUILD.json')))
    assert j['script'] == 'solutions/fusion-v4n/r0/priors/v2pool_bits.py'
    assert j['inputs']['in']['sha256'] == _build.sha256(p) == j['outputs']['out']['sha256']
    assert j['result'] == {'ok': True} and rec['outputs']['out']['size'] == os.path.getsize(p)


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); print('ok', k)
