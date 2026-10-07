"""Metric identity of a structure: stereo-stripped SMILES -> RDKit tautomer canonical form -> InChIKey first block.

The official metric canonicalises tautomers and compares InChIKey14 (RDKit pinned to 2026.03.3), and the host confirmed
that answers are stereo-stripped before canonicalisation (discussion 744556). Stripping stereo on our side too makes a
candidate's key equal the answer's key whenever the connectivity is the same. Formula and exact mass come from the
stereo-stripped molecule before tautomer canonicalisation (tautomers share both).
"""
import functools
import multiprocessing as mp
import warnings

import rdkit
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

rdBase.DisableLog('rdApp.*')
RDKIT_VERSION = '2026.03.3'
if rdkit.__version__ != RDKIT_VERSION:
    warnings.warn(f'RDKit {rdkit.__version__} != {RDKIT_VERSION} (metric pin): keys may differ from the grader')

_TAUT = None


def enumerator():
    """Process-local RDKit TautomerEnumerator (the metric's canonicaliser)."""
    global _TAUT
    if _TAUT is None:
        _TAUT = rdMolStandardize.TautomerEnumerator()
    return _TAUT


def stripped_mol(smiles):
    """Parsed molecule with all stereochemistry removed, or None if the SMILES does not parse."""
    if not isinstance(smiles, str) or not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
    except (ValueError, RuntimeError, TypeError):
        return None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return mol


def _key_of(mol):
    try:
        key = Chem.MolToInchiKey(enumerator().Canonicalize(mol))[:14]
    except (ValueError, RuntimeError, TypeError):
        return None
    return key or None


@functools.lru_cache(maxsize=1_000_000)
def ikey(smiles):
    """Metric key (InChIKey14 of the tautomer-canonical, stereo-stripped structure) or None."""
    mol = stripped_mol(smiles)
    return None if mol is None else _key_of(mol)


def describe(smiles):
    """(ikey, formula, exact_mass) from a single parse; all None if the SMILES does not parse."""
    mol = stripped_mol(smiles)
    if mol is None:
        return None, None, None
    try:
        formula = rdMolDescriptors.CalcMolFormula(mol)
        mass = rdMolDescriptors.CalcExactMolWt(mol)
    except (ValueError, RuntimeError, TypeError):
        formula, mass = None, None
    return _key_of(mol), formula, mass


def describe_many(smiles_list, workers=None, chunksize=512):
    """describe() over a list, in parallel worker processes; output order follows the input."""
    smiles_list = list(smiles_list)
    if workers == 1 or len(smiles_list) < 4 * chunksize:
        return [describe(s) for s in smiles_list]
    with mp.get_context('spawn').Pool(workers) as pool:
        return pool.map(describe, smiles_list, chunksize=chunksize)
