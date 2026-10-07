"""Molecule fingerprints: Morgan r2 + Morgan r3 + MACCS of the tautomer-canonical, stereo-stripped structure, bit-packed.

Layout (big-endian packed, `constants.FP_BYTES` bytes): bits [0, 2048) Morgan r2, [2048, 4096) Morgan r3,
[4096, 4263) MACCS (all 167 positions). Stereo variants and tautomers of one `ikey` share a fingerprint.
"""
import multiprocessing as mp

import numpy as np
from rdkit import DataStructs
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from isoranker import identity
from isoranker.constants import FP_BITS, FP_BYTES, FP_MACCS_BITS, FP_MORGAN_BITS

_GENS = None


def _generators():
    global _GENS
    if _GENS is None:
        _GENS = (rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_MORGAN_BITS),
                 rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FP_MORGAN_BITS))
    return _GENS


def _bits(bitvect, n):
    arr = np.zeros(n, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bitvect, arr)
    return arr.astype(bool)


def fingerprint(smiles):
    """Packed uint8 fingerprint of shape (FP_BYTES,), or None if the SMILES does not parse or featurisation fails."""
    mol = identity.stripped_mol(smiles)
    if mol is None:
        return None
    try:
        mol = identity.enumerator().Canonicalize(mol)
        g2, g3 = _generators()
        bits = np.concatenate([
            _bits(g2.GetFingerprint(mol), FP_MORGAN_BITS),
            _bits(g3.GetFingerprint(mol), FP_MORGAN_BITS),
            _bits(rdMolDescriptors.GetMACCSKeysFingerprint(mol), FP_MACCS_BITS),
        ])
    except (ValueError, RuntimeError, TypeError):
        return None
    return np.packbits(bits, bitorder='big')


def fingerprints_many(smiles_list, workers=None, chunksize=512):
    """(packed uint8 (n, FP_BYTES) with zero rows for failures, bool valid mask (n,)); parallel, order preserved."""
    smiles_list = list(smiles_list)
    if workers == 1 or len(smiles_list) < 4 * chunksize:
        fps = [fingerprint(s) for s in smiles_list]
    else:
        with mp.get_context('spawn').Pool(workers) as pool:
            fps = pool.map(fingerprint, smiles_list, chunksize=chunksize)
    packed = np.zeros((len(fps), FP_BYTES), dtype=np.uint8)
    valid = np.zeros(len(fps), dtype=bool)
    for i, fp in enumerate(fps):
        if fp is not None:
            packed[i] = fp
            valid[i] = True
    return packed, valid


def unpack(packed):
    """float32 (n, FP_BITS) 0/1 matrix from packed (n, FP_BYTES) fingerprints."""
    packed = np.atleast_2d(np.asarray(packed, dtype=np.uint8))
    return np.unpackbits(packed, axis=1, bitorder='big')[:, :FP_BITS].astype(np.float32)
