"""r0/tables builders on tiny synthetic inputs: featurizer equals casmi_engine.fp_and_mass, the bit rule, each table's filters,
dedup, exclusions, schema the engine loader expects, determinism, and the safe meta reader.

No competition data, no network (RDKit 2026.03.3, numpy, pandas, pyarrow; the embedded engine needs numba).
usage: python tests/test_r0_tables.py   (or pytest)
"""
import os, pickle, sys, tempfile

SOL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(SOL, 'r0', 'tables'))
import numpy as np
import pandas as pd
import common as C
import select_bits as SB
import build_coco as BC
import build_bio as BB
import build_pubchemlite as BP
import verify as V

SMILES = ['CCO', 'c1ccccc1O', 'CC(=O)Oc1ccccc1C(=O)O', 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C', 'OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O',
          'CCCCCCCCCCCCCCCC(=O)O', 'Clc1ccc(Br)cc1', 'C1CCC2(CC1)OCCO2', 'NC(Cc1c[nH]c2ccccc12)C(=O)O', 'O=P(O)(O)OCC(O)CO']
BITS = np.arange(C.ENGINE_NBITS, dtype=np.int64) * C.RAW_BITS // C.ENGINE_NBITS   # 6,930 spread columns: 867-byte rows


def key(smi):
    from rdkit import Chem
    return Chem.MolToInchiKey(Chem.MolFromSmiles(smi))[:14]


def test_featurizer_equals_engine():
    sys.path.insert(0, os.path.join(SOL, 'nb', 'embed', 'eng'))
    import casmi_engine as E
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'fp_bits.npy'); np.save(p, BITS)
        E._g.clear(); find = E.find; E.find = lambda n: p
        try:
            C.set_bits(BITS)
            for s in SMILES + ['not a smiles']:
                a, b = E.fp_and_mass(s), C.fp_and_mass(s)
                assert (a is None) == (b is None), s
                if a is not None:
                    assert np.array_equal(a[0], b[0]) and a[1] == b[1] and a[0].shape == (867,), s
        finally:
            E.find = find; E._g.clear()


def test_select_bits_rule_and_train_structures():
    from rdkit import Chem
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'train.parquet')
        pd.DataFrame({'inchikey14': ['B', 'A', 'B', None, 'C', 'D'],
                      'normalized_smiles': [SMILES[0], SMILES[1], SMILES[2], SMILES[3], None, 'xx']}).to_parquet(p)
        keys, smis = SB.train_structures(p)
        assert keys == ['A', 'B', 'D'] and smis == [SMILES[1], SMILES[0], 'xx'], 'first SMILES per key, keys sorted'
    bits, cnt, n = SB.select(SMILES + ['xx'], workers=1, lo=0.2, hi=0.8)
    raw = np.stack([C.raw_fingerprint(Chem.MolFromSmiles(s)) for s in SMILES])
    f = raw.mean(0)
    assert n == len(SMILES), 'unparsable SMILES dropped'
    assert np.array_equal(cnt, raw.sum(0)) and np.array_equal(bits, np.where((f >= 0.2) & (f <= 0.8))[0])
    assert bits.dtype == np.int64 and np.all(np.diff(bits) > 0)
    assert np.array_equal(SB.select(SMILES, workers=2, lo=0.2, hi=0.8)[0], bits), 'worker count does not change the list'


def test_coco_filters_dedup_schema_determinism():
    smiles = ['CC(=O)Oc1ccccc1C(=O)O',          # ok
              'OC(=O)c1ccccc1OC(C)=O',          # same key, later record: dropped
              'CC(=O)[O-].[Na+]',               # two fragments
              'C[N+](C)(C)CCO',                 # charged
              'CCCC',                           # 4 heavy atoms
              'CCCCCC(=O)O',                    # ok, 116 Da
              'CCO',                            # 3 heavy atoms (and < 100 Da)
              'C' * 100,                        # mass > 1300
              'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',   # train key
              'not a smiles',
              '[2H]C([2H])([2H])CCCCC(=O)O']    # isotope label (same key as the hexanoic acid above)
    ids = [f'CNP{i}' for i in range(len(smiles))]
    T, c = BC.build(ids, smiles, {key('CN1C=NC2=C1C(=O)N(C(=O)N2C)C')}, BITS, workers=1)
    assert list(T['keys']) == [key('CCCCCC(=O)O'), key(smiles[0])], 'mass-sorted, one per key'
    assert T['ids'] == ['CNP5', 'CNP0'] and c['duplicate_key_records'] == 1 and c['excluded_train_key_records'] == 1
    assert c['status'] == {'charge': 1, 'fragments': 1, 'heavy_atoms': 2, 'isotope': 1, 'mass': 1, 'ok': 4, 'parse': 1}
    assert T['fp'].dtype == np.uint8 and T['fp'].shape == (2, 867) and T['mass'].dtype == np.float64
    assert np.all(np.diff(T['mass']) >= 0)
    with tempfile.TemporaryDirectory() as d:
        bp = os.path.join(d, 'bits.npy'); np.save(bp, BITS)
        outs = [BC.write(T, os.path.join(d, f'o{i}'), bp, len(BITS)) for i in (1, 2)]
        T2, _ = BC.build(ids, smiles, {key('CN1C=NC2=C1C(=O)N(C(=O)N2C)C')}, BITS, workers=2)
        outs.append(BC.write(T2, os.path.join(d, 'o3'), bp, len(BITS)))
        for a, b, e in zip(*outs):
            assert C.sha256(a) == C.sha256(b) == C.sha256(e), os.path.basename(a)
        m = C.load_meta(os.path.join(d, 'o1', 'coco_meta.pkl'))
        assert set(m) == {'keys', 'smiles', 'nbits'} and m['keys'].dtype == object and m['nbits'] == 6930
        assert np.array_equal(np.load(os.path.join(d, 'o1', 'fp_bits.npy')), BITS), 'fp_bits.npy next to coco_fp.npy'


def _molblock(smi, isotope=False):
    from rdkit import Chem
    m = Chem.MolFromSmiles(smi)
    if isotope:
        m.GetAtomWithIdx(0).SetIsotope(13)
    return Chem.MolToMolBlock(m)


def test_bio_rules_and_sdf_reader():
    recs = [('ChEBI', 'CHEBI:1', '3', _molblock('CC(=O)[O-].[Na+]')),          # largest organic fragment, uncharged
            ('ChEBI', 'CHEBI:2', '2', _molblock('*CC(=O)O')),                 # dummy atom
            ('ChEBI', 'CHEBI:3', '2', _molblock('CCO', isotope=True)),        # isotope
            ('ChEBI', 'CHEBI:4', '2', _molblock('O=S(=O)(O)O')),              # no carbon
            ('ChEBI', 'CHEBI:5', '2', ''),                                    # empty
            ('ChEBI', 'CHEBI:6', '2', _molblock('c1ccccc1O')),                # COCONUT key
            ('LIPID MAPS LMSD', 'LMFA1', '', _molblock('CC(O)=O')),           # same key as CHEBI:1: ChEBI wins
            ('LIPID MAPS LMSD', 'LMFA2', '', _molblock('CCCCCCCCCCCCCCCC(=O)O'))]
    T, c = BB.build(recs, {key('c1ccccc1O')}, BITS, workers=1)
    assert T['keys'] == [key('CC(=O)O'), key('CCCCCCCCCCCCCCCC(=O)O')] and T['smiles'][0] == 'CC(=O)O'
    assert T['src_id'] == ['CHEBI:1', 'LMFA2'] and T['star'] == ['3', ''] and T['source'] == ['ChEBI', 'LIPID MAPS LMSD']
    assert c['records']['ChEBI'] == {'dummy': 1, 'empty': 1, 'isotope': 1, 'no_carbon': 1, 'ok': 2}
    assert c['duplicate_key_records'] == {'LIPID MAPS LMSD': 1} and c['excluded_coconut_keys'] == 1
    assert T['fp'].shape == (2, 867) and abs(T['mass'][0] - 60.0211293726) < 1e-6, 'no mass filter, neutral mass'
    with tempfile.TemporaryDirectory() as d:
        sdf = os.path.join(d, 'x.sdf')
        with open(sdf, 'w') as fh:
            for i, s in enumerate(['CCO', 'CCN']):
                fh.write(_molblock(s) + f'\n> <ChEBI ID>\nCHEBI:{i}\n\n> <STAR>\n{i + 2}\n\n$$$$\n')
        got = list(BB.sdf_records(sdf, 'ChEBI ID'))
        assert [(g[0], g[1]) for g in got] == [('CHEBI:0', '2'), ('CHEBI:1', '3')] and got[0][2].endswith('M  END')
        BB.write(T, d)
        m = C.load_meta(os.path.join(d, 'bio_meta.pkl'))
        assert set(m) == {'keys', 'smiles', 'source', 'src_id', 'star'} and isinstance(m['keys'], list)
        assert list(pd.read_parquet(os.path.join(d, 'bio_structures.parquet')).columns) == [
            'inchikey14', 'smiles', 'source', 'source_id', 'chebi_star', 'monoisotopic_mass']


def test_pubchemlite_rules():
    smiles = ['CC(=O)Oc1ccccc1C(=O)O', 'CCO', 'c1ccccc1O', 'OC(=O)c1ccccc1OC(C)=O', 'not a smiles', 'CCCCCC(=O)O']
    mono = [180.0423, 46.0419, 120.0, 180.0423, 150.0, 116.08373]   # synthetic masses: phenol placed in range
    fb = [key(s) if s != 'not a smiles' else 'XXXXXXXXXXXXXX' for s in smiles]
    T, c = BP.build([str(i) for i in range(6)], fb, smiles, mono, {key('c1ccccc1O')}, BITS, workers=1)
    assert list(T['keys']) == [key('CCCCCC(=O)O'), key(smiles[0])] and T['cid'] == ['5', '0']
    assert list(T['smiles']) == ['CCCCCC(=O)O', smiles[0]], 'CSV SMILES kept verbatim'
    assert np.array_equal(T['mass'], [116.08373, 180.0423]), 'mass = MonoisotopicMass'
    assert c['in_mass_range'] == 5 and c['status'] == {'duplicate_key': 1, 'excluded_coconut': 1, 'parse': 1}, c
    with tempfile.TemporaryDirectory() as d:
        BP.write(T, d, len(BITS))
        m = C.load_meta(os.path.join(d, 'pubchemlite_meta.pkl'))
        assert set(m) == {'keys', 'smiles', 'nbits'} and m['smiles'].dtype == object


def test_meta_reader_refuses_code_and_verify_runs():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'evil.pkl')
        with open(p, 'wb') as fh:
            pickle.dump({'keys': [os.getcwd]}, fh)
        try:
            C.load_meta(p)
            raise AssertionError('a pickled function was loaded')
        except pickle.UnpicklingError:
            pass
        T, _ = BP.build(['0', '1'], [key('CCCCCC(=O)O'), key('c1ccccc1O')], ['CCCCCC(=O)O', 'c1ccc(O)cc1'],
                        [116.08373, 194.0], set(), BITS, workers=1)
        a, b = os.path.join(d, 'a'), os.path.join(d, 'b')
        BP.write(T, a, len(BITS)); BP.write(T, b, len(BITS))
        rep = V.compare('pcl', a, b)
        assert rep['overlap'] == {'both': 2, 'ours_only': 0, 'public_only': 0} and rep['on_overlap']['fp_identical'] == 2


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
