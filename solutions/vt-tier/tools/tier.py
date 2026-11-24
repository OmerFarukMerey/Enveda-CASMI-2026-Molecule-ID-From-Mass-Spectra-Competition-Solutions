"""Memory-mapped tier rows, transform loading, and pinned RDKit identity functions."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from functools import cache
from pathlib import Path

import numpy as np
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDKIT = '2026.03.3'
TRANSFORMS = (
    'hydroxyl_arom', 'hydroxyl_aliph', 'hydroxyl_ch', 'methyl_O', 'methyl_N',
    'methyl_c', 'methoxy_arom', 'acetyl_O', 'acetyl_N', 'malonyl_O', 'hexose_O',
    'pentose_O', 'deoxyhexose_O', 'glucuronyl_O', 'hexose_C', 'sulfate_O',
    'prenyl_c', 'prenyl_O', 'ethyl_O', 'hydrogenate_CC', 'hydrogenate_CO',
    'dehydrogenate', 'oxidize_CHOH', 'carboxyl_c', 'carboxyl_CH3', 'amine_c',
    'chloro_c', 'coumaroyl_O', 'feruloyl_O', 'caffeoyl_O', 'galloyl_O', 'benzoyl_O',
    'demethyl_O', 'demethyl_N', 'dehydroxyl_arom', 'dehydroxyl_aliph', 'deacetyl_O',
    'dehexose', 'depentose', 'dedeoxyhexose', 'demalonyl', 'desulfate', 'deprenyl',
    'decarboxyl', 'demethoxy',
)


def require_rdkit() -> None:
    if rdkit.__version__ != RDKIT:
        raise RuntimeError(f'RDKit {RDKIT} required; found {rdkit.__version__}')
    RDLogger.DisableLog('rdApp.*')


@cache
def tautomer() -> rdMolStandardize.TautomerEnumerator:
    return rdMolStandardize.TautomerEnumerator()


def inchi14(mol, metric: bool = True) -> str:
    """Return the InChIKey first block, or an empty string on failed conversion."""
    try:
        if metric:
            mol = tautomer().Canonicalize(mol)
        return Chem.MolToInchiKey(mol)[:14]
    except (ValueError, RuntimeError):
        return ''


def exact_mass(mol) -> float:
    return rdMolDescriptors.CalcExactMolWt(mol)


def smiles_form(mol, mode: str) -> str:
    if mode == 'tautomer':
        mol = tautomer().Canonicalize(mol)
    if mode == 'nostereo':
        mol = Chem.Mol(mol)
        Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, isomericSmiles=mode in ('isomeric', 'nostereo'))


def parent_mol(smiles: str, order: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None and order != 'stored':
        mol = Chem.MolFromSmiles(smiles_form(mol, order))
    return mol


@cache
def apply_transform(derive_path: Path):
    """Load only the attached upstream casmi package; names are in reference bit order."""
    path = derive_path.resolve()
    for name in [m for m in sys.modules if m == 'casmi' or m.startswith('casmi.')]:
        del sys.modules[name]
    sys.path.insert(0, str(path.parent.parent))
    try:
        from casmi import derive
    finally:
        sys.path.pop(0)
    if Path(derive.__file__).resolve() != path:
        raise ValueError(f'Expected {path}, imported {derive.__file__}')
    if set(derive._TRANSFORMS) != {*TRANSFORMS, 'dehexose2'}:
        raise ValueError(f'Unexpected transform table in {path}')
    if derive._TRANSFORMS['dehexose2'] != derive._TRANSFORMS['dehexose']:
        raise ValueError('dehexose2 alias no longer matches dehexose')
    return derive.apply_transform


_ATOM = re.compile(r'\[[^\]]+\]|Cl|Br|[BCNOPSFI]|[bcnops]')


def heavy_atoms(smiles: bytes) -> int:
    """Heavy-atom count read from a SMILES string (bracket atoms count unless they are explicit hydrogens)."""
    n = 0
    for tok in _ATOM.findall(smiles.decode('ascii')):
        n += not (tok.startswith('[') and tok[1:].lstrip('0123456789') in ('H]', 'H+]', 'H-]'))
    return n


def sha256(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + '\n')


class Tier:
    """An offset-indexed ASCII tier; the offset array has a terminal sentinel."""

    def __init__(self, mass_file: Path, fields: tuple[str, ...] = ()):
        self.mass_file = mass_file
        prefix = mass_file.name.removesuffix('mass.npy')
        self.arrays = {
            name: np.load(mass_file.with_name(f'{prefix}{name}.npy'), mmap_mode='r', allow_pickle=False)
            for name in ('mass', 'off', 'smiles', *fields)
        }
        self.mass = self.arrays['mass']
        self.offset = self.arrays['off']
        self.raw = self.arrays['smiles']
        n = len(self.mass)
        if (self.raw.dtype.itemsize != 1 or self.offset.dtype.kind not in 'iu'
                or self.offset.shape != (n + 1,) or self.offset[0] != 0
                or self.offset[-1] != len(self.raw)
                or any(self.arrays[f].shape != (n,) for f in fields)):
            raise ValueError(f'Invalid layout in {mass_file}')

    def __len__(self) -> int:
        return len(self.mass)

    def names(self) -> list[str]:
        return json.loads(self.mass_file.with_name('vt_tf_names.json').read_text())

    def window(self, mass: float, tol: float) -> tuple[int, int]:
        lo = self.mass.searchsorted(mass - tol, side='left')
        hi = self.mass.searchsorted(mass + tol, side='right')
        return int(lo), int(hi)

    def smiles(self, i: int) -> bytes:
        return self.raw[self.offset[i]:self.offset[i + 1]].tobytes()

    def rows(self, lo: int = 0, hi: int | None = None, batch: int = 8192):
        hi = len(self) if hi is None else hi
        for start in range(lo, hi, batch):
            stop = min(start + batch, hi)
            off = self.offset[start:stop + 1]
            block = self.raw[off[0]:off[-1]].tobytes()
            positions = (off - off[0]).tolist()
            for i, (a, b) in enumerate(zip(positions, positions[1:]), start):
                yield i, block[a:b]
