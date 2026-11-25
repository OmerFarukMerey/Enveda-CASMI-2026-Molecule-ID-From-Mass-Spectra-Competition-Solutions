"""Pool-parent descriptors and batched lexical features for packed ASCII tier SMILES."""
from __future__ import annotations

import re

import numpy as np

ELEMENTS = ('C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I', 'B')
ELEMENT_ID = {element: i for i, element in enumerate(ELEMENTS, 1)}
FORMULA = re.compile(r'([A-Z][a-z]?)(\d*)')
PARENT_NAMES = ('parent_src', 'parent_np_likeness', 'parent_mass', 'parent_n_heavy',
                *(f'parent_formula_{e}' for e in ELEMENTS))
PRODUCT_NAMES = ('product_bytes', *(f'product_{e}' for e in ELEMENTS), 'product_aromatic', 'product_ring_digits')
CHAR_KIND = np.zeros(256, np.uint8)
for symbol, code in ELEMENT_ID.items():
    if len(symbol) == 1:
        CHAR_KIND[ord(symbol)] = code
        CHAR_KIND[ord(symbol.lower())] = code
AROMATIC = np.zeros(256, bool)
AROMATIC[list(b'bcnops')] = True
DIGIT = np.zeros(256, bool)
DIGIT[ord('0'):ord('9') + 1] = True
LOWER = np.zeros(256, bool)
LOWER[ord('a'):ord('z') + 1] = True
# Deterministic fingerprint of heavy-element counts, for a lossless shortlist before exact key checks.
# A collision only sends an extra SMILES to RDKit; H is not invariant to protonation.
SIGNATURE_COLS = [i for i, element in enumerate(ELEMENTS, 1) if element != 'H']
SIGNATURE_WEIGHTS = np.random.default_rng(60812).integers(1, 1 << 40, len(SIGNATURE_COLS), dtype=np.int64)


def parent_features(table) -> np.ndarray:
    matrix = np.empty((len(table), len(PARENT_NAMES)), np.float32)
    for i, column in enumerate(('src', 'np_likeness', 'mass', 'n_heavy')):
        matrix[:, i] = table[column].to_numpy()
    formula = matrix[:, 4:]
    formula.fill(0)
    for row, text in zip(formula, table['formula'].to_pylist(), strict=True):
        for element, count in FORMULA.findall(text or ''):
            if element in ELEMENT_ID:
                row[ELEMENT_ID[element] - 1] += int(count or 1)
    return matrix


def product_features(raw: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Count elements and aromatic atoms, excluding bracket digits from ring-digit counts."""
    out = np.empty((len(offsets) - 1, len(PRODUCT_NAMES)), np.float32)
    if not len(out):
        return out
    # The entire block consists of nonempty complete SMILES; no Python per product.
    starts = offsets[:-1].astype(np.intp, copy=False)
    out[:, 0] = np.diff(offsets)
    kind = CHAR_KIND[raw]
    aromatic = AROMATIC[raw]
    digits = DIGIT[raw]
    opens = np.flatnonzero(raw == ord('['))
    if opens.size:
        closes = np.flatnonzero(raw == ord(']'))
        digit_pos = np.flatnonzero(digits)
        inside = np.searchsorted(opens, digit_pos) != np.searchsorted(closes, digit_pos)
        digits[digit_pos[inside]] = False
        atom = opens + 1
        while (isotope := DIGIT[raw[atom]]).any():
            atom[isotope] += 1
        first = atom[LOWER[raw[atom + 1]]]
        # Bracketed 2-letter atoms (e.g. Na, Sc, aromatic se) are not two atoms.
        # Cl and Br are set below in the same pass as their unbracketed spellings.
        kind[first] = 0
        kind[first + 1] = 0
        aromatic[first] = LOWER[raw[first]]
        aromatic[first + 1] = False
    for symbol in ('Cl', 'Br'):
        first = np.flatnonzero((raw[:-1] == ord(symbol[0])) & (raw[1:] == ord(symbol[1])))
        kind[first] = ELEMENT_ID[symbol]
        kind[first + 1] = 0
    for i in ELEMENT_ID.values():
        out[:, i] = np.add.reduceat(kind == i, starts, dtype=np.int32)
    out[:, -2] = np.add.reduceat(aromatic, starts, dtype=np.int32)
    out[:, -1] = np.add.reduceat(digits, starts, dtype=np.int32)
    return out


def pack_smiles(smiles) -> tuple[np.ndarray, np.ndarray]:
    packed = b''.join(smiles)
    offset = np.empty(len(smiles) + 1, dtype=np.int64)
    offset[0] = 0
    np.cumsum([len(x) for x in smiles], dtype=np.int64, out=offset[1:])
    return np.frombuffer(packed, np.uint8), offset


def take_products(tier, rows: np.ndarray) -> np.ndarray:
    """Extract selected rows from a (possibly memory-mapped) tier into one packed block."""
    raw = memoryview(tier.raw)
    starts = tier.offset[rows].tolist()
    ends = tier.offset[rows + 1].tolist()
    return product_features(*pack_smiles([raw[a:b] for a, b in zip(starts, ends, strict=True)]))


def product_signature(features: np.ndarray) -> np.ndarray:
    return features[:, SIGNATURE_COLS].astype(np.int64) @ SIGNATURE_WEIGHTS


def feature_names(transforms: list[str]) -> list[str]:
    return ['npar', *(f'tf_{name}' for name in transforms), *PARENT_NAMES, *PRODUCT_NAMES]


def route_features(mask, npar, parent, product, n_transforms: int) -> np.ndarray:
    """Use the transform indicators losslessly, never casting the 64-bit mask to a float."""
    result = np.empty((len(mask), 1 + n_transforms + len(PARENT_NAMES) + len(PRODUCT_NAMES)), np.float32)
    result[:, 0] = npar
    for bit in range(n_transforms):
        result[:, bit + 1] = (mask >> np.uint64(bit)) & np.uint64(1)
    start = n_transforms + 1
    result[:, start:start + len(PARENT_NAMES)] = parent
    result[:, start + len(PARENT_NAMES):] = product
    return result
