"""Metric identity: stereo forms of one structure share a key (host rule 744556); tautomers share a key; isomers differ."""
from isoranker.identity import describe, describe_many, ikey

# Discussion 744556: without stripping, these two spellings of one structure get different metric keys.
WITH_STEREO = 'C=C1C[C@@H](OC(=O)[C@@]2(C)O[C@H]2C)[C@H]2C(=C)C(=O)O[C@@H]2[C@H]2C(C)=CC(=O)[C@@H]12'
WITHOUT = 'C=C1CC(OC(=O)C2(C)OC2C)C2C(=C)C(=O)OC2C2C(C)=CC(=O)C12'


def test_stereo_spellings_share_the_answer_key():
    assert ikey(WITHOUT) == 'SRMRLHNLDDQJLJ'
    assert ikey(WITH_STEREO) == ikey(WITHOUT)


def test_tautomers_share_a_key_and_constitutional_isomers_do_not():
    assert ikey('Oc1ccccn1') == ikey('O=c1cccc[nH]1')          # 2-hydroxypyridine / 2-pyridone
    assert ikey('CCO') != ikey('COC')                          # ethanol / dimethyl ether


def test_unparseable_input_gives_none():
    assert ikey('not a smiles') is None
    assert ikey('') is None
    assert describe('C1CC') == (None, None, None)


def test_describe_formula_and_mass_ignore_stereo():
    key, formula, mass = describe('C[C@H](N)C(=O)O')
    assert (key, formula) == (ikey('CC(N)C(=O)O'), 'C3H7NO2')
    assert abs(mass - 89.047678) < 1e-5


def test_describe_many_keeps_input_order_in_parallel():
    smiles = ['CCO', 'COC', 'c1ccccc1', 'bad'] * 600
    assert describe_many(smiles, workers=2, chunksize=64) == [describe(s) for s in smiles]
