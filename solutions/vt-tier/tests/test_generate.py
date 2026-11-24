"""End-to-end generator tests on a tiny synthetic pool with a stand-in transform table (no competition data)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

import generate  # noqa: E402
import tier  # noqa: E402
from tier import TRANSFORMS, Tier, inchi14  # noqa: E402
from rdkit import Chem  # noqa: E402

REAL = {'hydroxyl_arom': '[c;H1:1]>>[c:1]O', 'methyl_O': '[O;H1;!$(OC=O):1]>>[O:1]C',
        'demethyl_O': '[O:1][CH3]>>[O:1]'}
DERIVE = '''
from rdkit.Chem import AllChem
REAL = %r
_TRANSFORMS = {n: (REAL.get(n, '[#200]>>[#200]'), {}) for n in %r}
_TRANSFORMS['dehexose2'] = _TRANSFORMS['dehexose']
def apply_transform(mol, name, max_products=64):
    out, seen = [], set()
    for p in AllChem.ReactionFromSmarts(_TRANSFORMS[name][0]).RunReactants((mol,)):
        from rdkit import Chem
        m = p[0]
        try:
            Chem.SanitizeMol(m); s = Chem.MolToSmiles(m)
        except Exception:
            continue
        if s not in seen:
            seen.add(s); out.append(m)
        if len(out) >= max_products:
            break
    return out
''' % (REAL, list(TRANSFORMS))
POOL = ['c1ccccc1O', 'COc1ccccc1', 'CCO', 'Oc1ccc(O)cc1']
POLICY = generate.Policy('stored', 'nonisomeric', 64, 'metric_key', 'metric_key', 'metric_key', ('base',), 'product')


def write_tier(path: Path, smiles: list[str]) -> None:
    rows = sorted((tier.exact_mass(Chem.MolFromSmiles(s)), s) for s in smiles)
    raw = [s.encode() for _, s in rows]
    np.save(path / 'pc_mass.npy', np.array([m for m, _ in rows]))
    np.save(path / 'pc_off.npy', np.concatenate([[0], np.cumsum([len(s) for s in raw])]).astype(np.int64))
    np.save(path / 'pc_smiles.npy', np.frombuffer(b''.join(raw), np.uint8))

@pytest.fixture(scope='module')
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp('vt')
    derive = root / 'casmi' / 'derive.py'
    derive.parent.mkdir()
    (derive.parent / '__init__.py').write_text('')  # regular package: wins over a namespace or later casmi on sys.path
    derive.write_text(DERIVE)
    pool = root / 'pool_meta.parquet'
    pq.write_table(pa.table({'smiles': POOL, 'key': [inchi14(Chem.MolFromSmiles(s)) for s in POOL]}), pool)
    out = root / 'out'
    out.mkdir()
    write_tier(root, ['COc1ccc(O)cc1', 'CCOC'])
    tier.apply_transform.cache_clear()
    stats = generate.route_worker((0, len(POOL), pool, derive, out, '00-00', POLICY))
    generate.write_json(out / 'vt-routes-stage-00.json', {
        'pool_size': len(POOL), 'pool_sha256': 'p', 'derive_sha256': 'd', 'code_sha256': generate.code_sha256(),
        'rdkit': tier.RDKIT, 'policy': json.loads(json.dumps(generate.asdict(POLICY))), 'shard': 0, 'shards': 1,
        'workers': [stats], 'runtime_seconds': 0})
    pc = generate.pc_worker(([(root / 'pc_mass.npy', 0, 2)], out, '00-00', 'metric_key'))
    generate.write_json(out / 'vt-pc-stage-00.json', {
        'inputs': {'base': 2}, 'match': 'metric_key', 'rdkit': tier.RDKIT, 'code_sha256': generate.code_sha256(),
        'shard': 0, 'shards': 1, 'workers': [pc], 'runtime_seconds': 0})
    final = root / 'final'
    args = argparse.Namespace(stages=out, out=final, tmp=root, workers=1, limits={}, input=None)
    final.mkdir()
    generate.merge_stage(args, POLICY)
    return final, derive


def test_layout_and_content(built):
    final, _ = built
    manifest = json.loads((final / 'MANIFEST.json').read_text())
    t = Tier(final / 'vt_mass.npy', ('npar', 'tfmask', 'pc', 'parent'))
    assert len(t) == manifest['rows'] and np.all(np.diff(t.mass) >= 0)
    rows = {t.smiles(i).decode(): i for i in range(len(t))}
    pool_keys = {inchi14(Chem.MolFromSmiles(s)) for s in POOL}
    assert all(inchi14(Chem.MolFromSmiles(s)) not in pool_keys for s in rows)
    assert len(rows) == len(t) and {t.arrays[k].dtype.str for k in ('npar', 'tfmask', 'pc')} == {'<u2', '<u8', '|u1'}
    assert 'COc1ccccc1O' in rows                      # one route (anisole hydroxyl_arom)
    assert 'COc1ccc(O)cc1' in rows                    # two parents: anisole (hydroxyl_arom), hydroquinone (methyl_O)
    i = rows['COc1ccc(O)cc1']
    assert t.arrays['pc'][i] == 1 and t.arrays['parent'][i] == 1
    bits = int(t.arrays['tfmask'][i])
    assert bits == (1 << TRANSFORMS.index('hydroxyl_arom')) | (1 << TRANSFORMS.index('methyl_O'))
    assert t.arrays['npar'][i] == 2
    assert t.arrays['pc'][rows['COc1ccccc1O']] == 0 and t.arrays['npar'][rows['COc1ccccc1O']] == 1
    assert manifest['files']['vt_mass.npy']['sha256'] == tier.sha256(final / 'vt_mass.npy')
    prod, parent, tf = (np.load(final / f'vt_poolhit_{k}.npy') for k in ('prod', 'parent', 'tf'))
    triples = set(zip(prod.tolist(), parent.tolist(), tf.tolist()))
    assert prod.dtype == np.int32 and parent.dtype == np.int32 and tf.dtype == np.uint8
    assert (1, 0, TRANSFORMS.index('methyl_O')) in triples      # phenol -> anisole is pool row 1
    assert (0, 1, TRANSFORMS.index('demethyl_O')) in triples
    assert len(triples) == len(prod)


def test_policy_rejects_unknown_values():
    with pytest.raises(ValueError):
        generate.Policy('x', 'nonisomeric', 64, 'smiles', 'smiles', 'smiles', ('base',), 'product')
    with pytest.raises(ValueError):
        generate.Policy('stored', 'nonisomeric', 0, 'smiles', 'smiles', 'smiles', ('base',), 'product')


def test_transform_loader_rejects_wrong_table(tmp_path):
    bad = tmp_path / 'casmi' / 'derive.py'
    bad.parent.mkdir()
    bad.write_text('_TRANSFORMS = {}\ndef apply_transform(*a, **k): return []\n')
    tier.apply_transform.cache_clear()
    sys.modules.pop('casmi', None)
    sys.modules.pop('casmi.derive', None)
    with pytest.raises(ValueError):
        tier.apply_transform(bad)


def test_heavy_atom_count_matches_rdkit():
    for smi in ('CCO', 'c1ccccc1Cl', 'CC(=O)[O-]', '[NH4+].[Cl-]', 'OC1OC(CO)C(O)C(O)C1O', 'CCBr', 'c1ccc2[nH]ccc2c1', '[2H]C'):
        assert tier.heavy_atoms(smi.encode()) == Chem.MolFromSmiles(smi).GetNumHeavyAtoms(), smi


def test_merge_size_filter_drops_large_products(built, tmp_path):
    final, _ = built
    t = Tier(final / 'vt_mass.npy', ('npar', 'tfmask', 'pc', 'parent'))
    sizes = sorted(tier.heavy_atoms(t.smiles(i)) for i in range(len(t)))
    assert sizes[-1] > sizes[0]
    kept = list(generate.aggregate_routes(0, [], {}))
    assert kept == []
    assert generate.keep_row(b'CCO', {'max_heavy': 3}) and not generate.keep_row(b'CCCO', {'max_heavy': 3})
    assert not generate.keep_row(b'CCO', {'max_smiles_len': 2})


def test_parent_mass_filter_applies_to_route_rows(built):
    final, _ = built
    files = sorted((final.parent / 'out').glob('vt-routes-0*.parquet'))
    everything = {r[2] for part in range(generate.BUCKETS) for r in generate.aggregate_routes(part, files, {}).values()}
    only_parent_1 = np.array([False, True, False, False])
    kept = {r[2] for part in range(generate.BUCKETS)
            for r in generate.aggregate_routes(part, files, {}, only_parent_1).values()}
    assert everything > kept == {1}
