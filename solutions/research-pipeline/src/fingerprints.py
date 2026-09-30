"""Structure fingerprint shared by the spectrum→fingerprint model and the candidate pool.

Bits = Morgan (radius 2, 4096 bits, RDKit generator) followed by the 167 MACCS keys: FP_BITS = 4263.
Stored packed (numpy.packbits, big-endian bit order) as FP_BYTES uint8 per structure.
"""

from __future__ import annotations

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

MORGAN_RADIUS = 2
MORGAN_BITS = 4096
MACCS_BITS = 167
FP_BITS = MORGAN_BITS + MACCS_BITS
FP_BYTES = (FP_BITS + 7) // 8

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)


def fingerprint_bits(smiles: str) -> np.ndarray | None:
    """Boolean array of length FP_BITS, or None if the SMILES does not parse."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return None
    bits = np.zeros(FP_BITS, dtype=bool)
    bits[:MORGAN_BITS] = _MORGAN.GetFingerprintAsNumPy(mol).astype(bool)
    maccs = rdMolDescriptors.GetMACCSKeysFingerprint(mol)
    bits[MORGAN_BITS + np.fromiter(maccs.GetOnBits(), dtype=np.int64)] = True
    return bits


def pack(bits: np.ndarray) -> np.ndarray:
    return np.packbits(bits.astype(bool), axis=-1)


def unpack(packed: np.ndarray) -> np.ndarray:
    """(…, FP_BYTES) uint8 → (…, FP_BITS) float32."""
    return np.unpackbits(packed, axis=-1, count=FP_BITS).astype(np.float32)
