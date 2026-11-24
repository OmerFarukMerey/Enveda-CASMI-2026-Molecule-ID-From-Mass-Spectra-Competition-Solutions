"""Tier comparison tests: identical tiers agree fully; a tautomer-spelled row still counts as a shared metric key."""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

import compare  # noqa: E402
import tier  # noqa: E402
from test_generate import POOL, built  # noqa: E402,F401


def lay_out(root: Path, final: Path, mutate=None):
    ref = root / 'datasets/ishankarnick/casmi26-vt0'
    own = root / 'notebooks/ilkeryasin8/casmi26-vt-merge'
    pool = root / 'datasets/ahmedberatozer/casmi26-v2-pool'
    for d in (ref, own, pool):
        d.mkdir(parents=True)
    for f in final.glob('vt_*.npy'):
        shutil.copy(f, ref / f.name)
        shutil.copy(f, own / f.name)
    shutil.copy(final / 'vt_tf_names.json', ref)
    shutil.copy(final / 'vt_tf_names.json', own)
    shutil.copy(final / 'comparison-pool-exclusions.parquet', own)
    pool_file = pool / 'pool_meta.parquet'
    keys = [tier.inchi14(compare.Chem.MolFromSmiles(s)) for s in POOL]
    pq.write_table(pa.table({'key': keys, 'src': np.array([1, 1, 2, 3], np.int8)}), pool_file)
    manifest = json.loads((final / 'MANIFEST.json').read_text())
    manifest['pool_sha256'] = tier.sha256(pool_file)
    (own / 'MANIFEST.json').write_text(json.dumps(manifest))
    if mutate:
        mutate(own)
    return ref, own


def run(root: Path, tmp: Path):
    tmp.mkdir()
    args = argparse.Namespace(input=root, out=tmp, shard=0, shards=1, workers=1, stages=tmp, exclusions=None)
    compare.index_stage(args)
    shutil.copy(next(root.rglob('comparison-pool-exclusions.parquet')), tmp)
    compare.summary_stage(args)
    return json.loads((tmp / 'comparison.json').read_text())


def test_identical_tiers(built, tmp_path):  # noqa: F811
    final, _ = built
    root = tmp_path / 'in'
    lay_out(root, final)
    result = run(root, tmp_path / 'out')
    assert result['overlap']['reference_to_ours'] == result['overlap']['ours_to_reference'] == 1.0
    assert result['overlap']['r1_overlap_pass']
    assert result['agreement']['exact']['mass_exact']['fraction'] == 1.0
    assert result['agreement']['exact']['tfmask_equal']['fraction'] == 1.0
    assert not any(k.startswith('reference_only') or k.startswith('own_only') for k in result['counts'])
    assert sum(v['reference'] for v in result['per_parent_src'].values()) == result['overlap']['reference_keys']


def test_missing_and_extra_rows_are_classified(built, tmp_path):  # noqa: F811
    final, _ = built
    root = tmp_path / 'in'

    def drop_first_row(own):
        """Make 'ours' lack the first mass-sorted row by shrinking its mass/off/smiles views consistently."""
        n = len(np.load(own / 'vt_mass.npy'))
        off = np.load(own / 'vt_off.npy')
        raw = np.load(own / 'vt_smiles.npy')
        np.save(own / 'vt_smiles.npy', raw[off[1]:])
        np.save(own / 'vt_off.npy', off[1:] - off[1])
        for name in ('mass', 'npar', 'tfmask', 'pc', 'parent'):
            np.save(own / f'vt_{name}.npy', np.load(own / f'vt_{name}.npy')[1:])
        assert len(np.load(own / 'vt_mass.npy')) == n - 1

    lay_out(root, final, drop_first_row)
    result = run(root, tmp_path / 'out')
    o = result['overlap']
    assert o['reference_to_ours'] < 1.0 and o['ours_to_reference'] == 1.0 and not o['r1_overlap_pass']
    assert sum(result['counts'].get(k, 0) for k in result['counts'] if k.startswith('reference_only')) == 1
