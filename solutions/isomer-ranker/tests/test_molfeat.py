"""Tests for molfeat fingerprints and the build_pool CLI (synthetic data only)."""
import hashlib
import json

import build_pool
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from isoranker import identity
from isoranker.constants import FP_BITS, FP_BYTES, FP_MORGAN_BITS
from isoranker.molfeat import fingerprint, fingerprints_many, unpack
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors


def test_stereo_and_tautomers_share_isomers_differ():
    assert np.array_equal(fingerprint('C[C@H](N)C(=O)O'), fingerprint('CC(N)C(=O)O'))
    assert np.array_equal(fingerprint('Oc1ccccn1'), fingerprint('O=c1cccc[nH]1'))
    assert not np.array_equal(fingerprint('CCO'), fingerprint('COC'))


def test_shape_dtype_and_bad_smiles():
    fp = fingerprint('CCO')
    assert fp.dtype == np.uint8 and fp.shape == (FP_BYTES,)
    for bad in ('not a smiles', '', None, 'C1CC'):
        assert fingerprint(bad) is None


def test_unpack_layout_maccs_block_last():
    bits = unpack(fingerprint('CCO')[None, :])
    assert bits.shape == (1, FP_BITS) and bits.dtype == np.float32
    maccs = np.array(list(rdMolDescriptors.GetMACCSKeysFingerprint(Chem.MolFromSmiles('CCO'))), dtype=np.float32)
    assert maccs[139] == 1  # OH key
    assert np.array_equal(bits[0, 2 * FP_MORGAN_BITS:], maccs)
    assert bits[0, :FP_MORGAN_BITS].sum() > 0 and bits[0, FP_MORGAN_BITS:2 * FP_MORGAN_BITS].sum() > 0


def test_fingerprints_many_parallel_order_and_mask():
    base = ['CCO', 'COC', 'bad', 'c1ccccc1O', 'CC(=O)N']
    smiles = [base[i % len(base)] + ('' if base[i % len(base)] == 'bad' else 'C' * (i % 7)) for i in range(4 * 64 + 3)]
    packed, valid = fingerprints_many(smiles, workers=2, chunksize=64)
    assert packed.shape == (len(smiles), FP_BYTES) and packed.dtype == np.uint8
    for i, s in enumerate(smiles):
        fp = fingerprint(s)
        assert valid[i] == (fp is not None)
        assert np.array_equal(packed[i], fp if fp is not None else np.zeros(FP_BYTES, np.uint8))


def _write_source(path):
    rows = [
        ('CCCCO', 'XXXXXXXXXXXXXX', False, True),
        ('C[C@H](N)C(=O)O', 'QNAYBMKLOCPYGJ', False, True),
        ('garbage(', None, False, True),
        ('CC(N)C(=O)O', 'QNAYBMKLOCPYGJ', True, False),
        ('CCOCC', 'RTZKZFJDLAIYFH', True, False),
        ('c1ccccc1', 'UHOVQNZJYSORNB', False, True),
    ]
    table = pa.table({
        'mass': pa.array([0.0] * len(rows), pa.float64()),
        'key14': pa.array([r[1] for r in rows], pa.string()),
        'canonical14': pa.array([r[1] for r in rows], pa.string()),
        'smiles': pa.array([r[0] for r in rows], pa.string()),
        'in_train': pa.array([r[2] for r in rows]),
        'coconut': pa.array([r[3] for r in rows]),
    })
    pq.write_table(table, path)


def _run(tmp_path, name):
    src = tmp_path / 'src.parquet'
    if not src.exists():
        _write_source(src)
    out = tmp_path / name
    assert build_pool.main(['--source', str(src), '--out', str(out), '--workers', '1']) == 0
    return out / 'pool'


def test_build_pool_merge_drop_sort_align_determinism(tmp_path):
    d = _run(tmp_path, 'a')
    pool = pq.read_table(d / 'pool.parquet').to_pandas()
    assert list(pool.columns) == ['ikey', 'smiles', 'formula', 'exact_mass', 'in_train', 'coconut', 'src_row']
    assert pool['ikey'].is_unique and len(pool) == 4
    ala = pool[pool['ikey'] == identity.ikey('CC(N)C(=O)O')].iloc[0]
    assert ala['in_train'] and ala['coconut'] and ala['smiles'] == 'CC(N)C(=O)O' and ala['src_row'] == 3
    keys = list(zip(pool['formula'], pool['ikey']))
    assert keys == sorted(keys)
    fp = np.load(d / 'fp.npy')
    assert fp.shape == (len(pool), FP_BYTES)
    for i, s in enumerate(pool['smiles']):
        assert np.array_equal(fp[i], fingerprint(s))
    m = json.loads((d / 'manifest.json').read_text())
    c = m['counts']
    assert c['bad_rows'] == 1 and c['duplicates_merged'] == 1 and c['kept'] == 4 and c['source_rows'] == 6
    assert c['stereo_key_changes'] == 1  # CCCCO row carries a fake canonical14
    d2 = _run(tmp_path, 'b')
    for f in ('pool.parquet', 'fp.npy'):
        assert hashlib.sha256((d / f).read_bytes()).digest() == hashlib.sha256((d2 / f).read_bytes()).digest()
