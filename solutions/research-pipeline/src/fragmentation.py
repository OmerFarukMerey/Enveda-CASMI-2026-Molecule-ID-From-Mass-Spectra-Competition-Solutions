"""Score MS/MS peaks against low-cost connected bond-cleavage fragments."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import isfinite

import numpy as np
from rdkit import Chem


_HYDROGEN_MASS = 1.00782503207
_ELECTRON_MASS = 0.00054857990946


@dataclass(frozen=True, slots=True)
class FragmentationSettings:
    max_cleavages: int = 2
    two_bond_weight: float = 0.6
    positive_shifts: tuple[int, ...] = (-2, -1, 0, 1, 2, 3)
    negative_shifts: tuple[int, ...] = (-3, -2, -1, 0, 1, 2)
    tolerance_da: float = 0.005
    tolerance_ppm: float = 10.0
    intensity_power: float = 1.0
    max_peaks: int = 50
    precursor_exclusion_da: float = 0.5
    max_pair_bonds: int = 150

    def __post_init__(self) -> None:
        if self.max_cleavages not in (1, 2):
            raise ValueError("max_cleavages must be 1 or 2")


@dataclass(frozen=True, slots=True)
class FragmentTable:
    masses: np.ndarray
    costs: np.ndarray


def _bridges(adjacency: list[list[tuple[int, int]]], omitted: int = -1) -> set[int]:
    """Find bridge edge IDs, optionally in the graph with one edge removed."""
    discovery = [-1] * len(adjacency)
    low = [0] * len(adjacency)
    bridges: set[int] = set()
    clock = 0

    def visit(atom: int, parent_edge: int) -> None:
        nonlocal clock
        discovery[atom] = low[atom] = clock
        clock += 1
        for neighbor, edge in adjacency[atom]:
            if edge == omitted or edge == parent_edge:
                continue
            if discovery[neighbor] < 0:
                visit(neighbor, edge)
                low[atom] = min(low[atom], low[neighbor])
                if low[neighbor] > discovery[atom]:
                    bridges.add(edge)
            else:
                low[atom] = min(low[atom], discovery[neighbor])

    for atom in range(len(adjacency)):
        if discovery[atom] < 0:
            visit(atom, -1)
    return bridges


def _components(
    adjacency: list[list[tuple[int, int]]], first: int, second: int = -1
) -> list[int]:
    """Return connected components as integer atom-set masks after two cuts."""
    remaining = (1 << len(adjacency)) - 1
    components: list[int] = []
    while remaining:
        start = remaining & -remaining
        remaining ^= start
        component = start
        stack = [start.bit_length() - 1]
        while stack:
            atom = stack.pop()
            for neighbor, edge in adjacency[atom]:
                neighbor_bit = 1 << neighbor
                if edge != first and edge != second and remaining & neighbor_bit:
                    remaining ^= neighbor_bit
                    component |= neighbor_bit
                    stack.append(neighbor)
        components.append(component)
    return components


def _record_components(
    fragments: dict[int, int],
    adjacency: list[list[tuple[int, int]]],
    edges: list[tuple[int, int]],
    cuts: tuple[int, ...],
) -> None:
    whole = (1 << len(adjacency)) - 1
    second = cuts[1] if len(cuts) == 2 else -1
    for component in _components(adjacency, cuts[0], second):
        if component == whole:
            continue
        boundary = sum(
            bool(component & (1 << edges[edge][0]))
            != bool(component & (1 << edges[edge][1]))
            for edge in cuts
        )
        if boundary < fragments.get(component, 3):
            fragments[component] = boundary


def fragment_table(
    smiles: str, settings: FragmentationSettings = FragmentationSettings()
) -> FragmentTable | None:
    """Enumerate distinct neutral masses of connected, low-cut atom sets."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or "." in smiles or len(Chem.GetMolFrags(mol)) != 1:
        return None
    heavy_atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    if not heavy_atoms:
        return None

    atom_index = {atom.GetIdx(): index for index, atom in enumerate(heavy_atoms)}
    edges = [
        (atom_index[bond.GetBeginAtomIdx()], atom_index[bond.GetEndAtomIdx()])
        for bond in mol.GetBonds()
        if bond.GetBeginAtomIdx() in atom_index and bond.GetEndAtomIdx() in atom_index
    ]
    adjacency: list[list[tuple[int, int]]] = [[] for _ in heavy_atoms]
    for edge, (begin, end) in enumerate(edges):
        adjacency[begin].append((end, edge))
        adjacency[end].append((begin, edge))

    whole = (1 << len(heavy_atoms)) - 1
    fragments: dict[int, int] = {whole: 0}
    original_bridges = _bridges(adjacency)
    for edge in original_bridges:
        _record_components(fragments, adjacency, edges, (edge,))

    if settings.max_cleavages == 2 and len(edges) <= settings.max_pair_bonds:
        for first, second in combinations(sorted(original_bridges), 2):
            _record_components(fragments, adjacency, edges, (first, second))
        for first in range(len(edges)):
            if first in original_bridges:
                continue
            for second in _bridges(adjacency, first):
                if second > first and second not in original_bridges:
                    _record_components(fragments, adjacency, edges, (first, second))

    periodic_table = Chem.GetPeriodicTable()
    atom_masses = [
        periodic_table.GetMostCommonIsotopeMass(atom.GetSymbol())
        + atom.GetTotalNumHs() * _HYDROGEN_MASS
        for atom in heavy_atoms
    ]
    collapsed: dict[float, int] = {}
    for atom_set, cost in fragments.items():
        mass = 0.0
        remaining = atom_set
        while remaining:
            bit = remaining & -remaining
            mass += atom_masses[bit.bit_length() - 1]
            remaining ^= bit
        rounded_mass = round(mass, 6)
        collapsed[rounded_mass] = min(cost, collapsed.get(rounded_mass, 3))
    masses = np.asarray(sorted(collapsed), dtype=np.float64)
    costs = np.asarray([collapsed[mass] for mass in masses], dtype=np.int8)
    return FragmentTable(masses=masses, costs=costs)


def prepare_peaks(
    precursor_mz: float,
    mzs,
    intensities,
    settings: FragmentationSettings = FragmentationSettings(),
) -> tuple[np.ndarray, np.ndarray]:
    """Filter, rank, and normalize observed fragment peaks."""
    if not isfinite(precursor_mz) or precursor_mz <= 0:
        raise ValueError("precursor_mz must be finite and positive")
    mz_array = np.asarray(list(mzs), dtype=np.float64)
    intensity_array = np.asarray(list(intensities), dtype=np.float64)
    if mz_array.ndim != 1 or intensity_array.ndim != 1 or len(mz_array) != len(intensity_array):
        raise ValueError("mzs and intensities must have equal one-dimensional lengths")
    valid = np.flatnonzero(
        np.isfinite(mz_array)
        & (mz_array > 0)
        & np.isfinite(intensity_array)
        & (intensity_array > 0)
        & (mz_array <= precursor_mz - settings.precursor_exclusion_da)
    )
    if len(valid) == 0 or settings.max_peaks <= 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    ranked = np.lexsort((valid, mz_array[valid], -intensity_array[valid]))
    kept = valid[ranked[: settings.max_peaks]]
    kept = kept[np.argsort(mz_array[kept], kind="stable")]
    weights = (intensity_array[kept] / np.max(intensity_array[kept])) ** settings.intensity_power
    return mz_array[kept], np.asarray(weights, dtype=np.float64)


def polarity_of(adduct: str | None) -> int:
    """Read the terminal charge sign of an adduct label."""
    if adduct is None:
        return 0
    label = adduct.strip()
    if label.endswith("+"):
        return 1
    if label.endswith("-"):
        return -1
    return 0


def score_spectrum(
    table: FragmentTable,
    peaks_mz: np.ndarray,
    peaks_weight: np.ndarray,
    polarity: int,
    settings: FragmentationSettings = FragmentationSettings(),
) -> float:
    """Return intensity-weighted coverage by singly charged fragment ions."""
    if polarity == 0 or len(peaks_mz) == 0 or len(table.masses) == 0:
        return 0.0
    shifts = settings.positive_shifts if polarity > 0 else settings.negative_shifts
    if not shifts:
        return 0.0
    electron_offset = -_ELECTRON_MASS if polarity > 0 else _ELECTRON_MASS
    ions = (table.masses[:, None] + np.asarray(shifts)[None, :] * _HYDROGEN_MASS + electron_offset).ravel()
    ion_costs = np.repeat(table.costs, len(shifts))
    tolerance = np.maximum(settings.tolerance_da, settings.tolerance_ppm * peaks_mz / 1e6)
    lower = peaks_mz - tolerance
    upper = peaks_mz + tolerance

    def explained(cost_mask: np.ndarray) -> np.ndarray:
        selected = np.sort(ions[cost_mask])
        if len(selected) == 0:
            return np.zeros(len(peaks_mz), dtype=bool)
        return np.searchsorted(selected, upper, side="right") > np.searchsorted(
            selected, lower, side="left"
        )

    full_credit = explained(ion_costs <= 1)
    partial_credit = explained(ion_costs == 2)
    multipliers = np.where(full_credit, 1.0, np.where(partial_credit, settings.two_bond_weight, 0.0))
    total_weight = np.sum(peaks_weight)
    if total_weight <= 0:
        return 0.0
    return float(np.dot(peaks_weight, multipliers) / total_weight)
