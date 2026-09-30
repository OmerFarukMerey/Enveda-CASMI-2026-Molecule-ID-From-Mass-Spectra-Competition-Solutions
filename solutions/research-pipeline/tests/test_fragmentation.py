"""Behavioral and exhaustive graph checks for the fragmentation scorer."""

from itertools import combinations
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
import pytest
from rdkit import Chem

from src.fragmentation import (
    FragmentTable,
    FragmentationSettings,
    fragment_table,
    polarity_of,
    prepare_peaks,
    score_spectrum,
)


H = 1.00782503207
ELECTRON = 0.00054857990946


def _brute_force_table(smiles: str) -> FragmentTable:
    """Remove every zero-, one-, and two-edge set on a plain adjacency list."""
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None
    atoms = list(mol.GetAtoms())
    assert all(atom.GetAtomicNum() > 1 for atom in atoms)
    edges = [(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()) for bond in mol.GetBonds()]
    adjacency: list[list[tuple[int, int]]] = [[] for _ in atoms]
    for edge_id, (begin, end) in enumerate(edges):
        adjacency[begin].append((end, edge_id))
        adjacency[end].append((begin, edge_id))

    fragments: dict[frozenset[int], int] = {}
    for number_of_cuts in range(3):
        for cuts in combinations(range(len(edges)), number_of_cuts):
            removed = set(cuts)
            unvisited = set(range(len(atoms)))
            while unvisited:
                component = {unvisited.pop()}
                stack = list(component)
                while stack:
                    for neighbor, edge_id in adjacency[stack.pop()]:
                        if edge_id not in removed and neighbor in unvisited:
                            unvisited.remove(neighbor)
                            component.add(neighbor)
                            stack.append(neighbor)
                boundary = sum((begin in component) != (end in component) for begin, end in edges)
                if len(component) == len(atoms) or 1 <= boundary <= 2:
                    key = frozenset(component)
                    fragments[key] = min(boundary, fragments.get(key, 3))

    periodic_table = Chem.GetPeriodicTable()
    atom_masses = [
        periodic_table.GetMostCommonIsotopeMass(atom.GetSymbol()) + atom.GetTotalNumHs() * H
        for atom in atoms
    ]
    collapsed: dict[float, int] = {}
    for atom_set, cost in fragments.items():
        mass = round(sum(atom_masses[index] for index in sorted(atom_set)), 6)
        collapsed[mass] = min(cost, collapsed.get(mass, 3))
    masses = np.asarray(sorted(collapsed), dtype=np.float64)
    return FragmentTable(masses, np.asarray([collapsed[mass] for mass in masses], dtype=np.int8))


_NATURAL_PRODUCTS = [
    "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",  # quercetin
    "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O",  # glucose
    "Oc1ccc(/C=C/c2cc(O)cc(O)c2)cc1",  # resveratrol
    "COc1cc(/C=C/C(=O)CC(=O)/C=C/c2ccc(O)c(OC)c2)ccc1O",  # curcumin
    "O=C1CC(c2ccc(O)cc2)Oc2cc(O)cc(O)c21",  # naringenin
    "COc1cc(C=O)ccc1O",  # vanillin
    "O=C(O)c1cc(O)c(O)c(O)c1",  # gallic acid
]

_ORACLE_SMILES = [
    "CCO",
    "CCCC",
    "CC(C)C",
    "CC(=O)O",
    "C1CCCCC1",
    "c1ccccc1",
    "c1ccc2ccccc2c1",  # naphthalene
    "C1CCC2(CC1)CCCC2",  # spiro system
    "Cn1cnc2c1c(=O)n(C)c(=O)n2C",  # caffeine
    "NCC(=O)NCC(=O)O",  # peptide-like amide
    "C[N+](C)(C)CCO",
    *_NATURAL_PRODUCTS[:1],
    *Random(2026).sample(_NATURAL_PRODUCTS[1:], 5),
]


@pytest.mark.parametrize("smiles", _ORACLE_SMILES)
def test_fragment_table_matches_exhaustive_reference(smiles: str) -> None:
    actual = fragment_table(smiles)
    assert actual is not None
    expected = _brute_force_table(smiles)
    assert actual.masses.dtype == np.float64
    assert actual.costs.dtype == np.int8
    assert np.all(np.diff(actual.masses) > 0)
    np.testing.assert_array_equal(actual.masses, expected.masses)
    np.testing.assert_array_equal(actual.costs, expected.costs)


def test_ethanol_fragments_have_exact_masses_and_costs() -> None:
    table = fragment_table("CCO")
    assert table is not None
    carbon = Chem.GetPeriodicTable().GetMostCommonIsotopeMass("C")
    oxygen = Chem.GetPeriodicTable().GetMostCommonIsotopeMass("O")
    ch3 = carbon + 3 * H
    ch2 = carbon + 2 * H
    oh = oxygen + H
    expected = {
        round(ch3, 6): 1,
        round(ch2, 6): 2,
        round(oh, 6): 1,
        round(ch3 + ch2, 6): 1,
        round(ch2 + oh, 6): 1,
        round(ch3 + ch2 + oh, 6): 0,
    }
    np.testing.assert_array_equal(table.masses, np.asarray(sorted(expected), dtype=np.float64))
    np.testing.assert_array_equal(table.costs, [expected[mass] for mass in table.masses])


def test_ring_needs_two_cuts() -> None:
    single = fragment_table("C1CCCCC1", FragmentationSettings(max_cleavages=1))
    paired = fragment_table("C1CCCCC1")
    assert single is not None and paired is not None
    assert single.costs.tolist() == [0]
    assert len(paired.masses) == 6
    assert sorted(paired.costs.tolist()) == [0, 2, 2, 2, 2, 2]


@pytest.mark.parametrize("smiles", ["C1(", "CC.O", "[H+]"])
def test_invalid_disconnected_or_no_heavy_atoms_return_none(smiles: str) -> None:
    assert fragment_table(smiles) is None


@pytest.mark.parametrize("cleavages", [0, 3])
def test_only_one_or_two_cleavages_are_valid(cleavages: int) -> None:
    with pytest.raises(ValueError, match="max_cleavages"):
        FragmentationSettings(max_cleavages=cleavages)


def test_pair_bond_cap_keeps_only_zero_and_one_cost_fragments() -> None:
    table = fragment_table("CCO", FragmentationSettings(max_pair_bonds=1))
    assert table is not None
    assert set(table.costs.tolist()) == {0, 1}
    assert len(table.masses) == 5


def test_prepare_peaks_filters_boundary_and_resolves_top_n_ties() -> None:
    settings = FragmentationSettings(max_peaks=3)
    mzs, weights = prepare_peaks(
        200.0,
        [30.0, 20.0, 40.0, 199.5, 199.5001, 0.0, np.nan, np.inf],
        [10.0, 10.0, 100.0, 20.0, 1000.0, 50.0, 50.0, 50.0],
        settings,
    )
    np.testing.assert_array_equal(mzs, [20.0, 40.0, 199.5])
    np.testing.assert_allclose(weights, [0.1, 1.0, 0.2])
    assert mzs.dtype == np.float64 and weights.dtype == np.float64


def test_prepare_peaks_intensity_power_and_empty_result() -> None:
    mzs, weights = prepare_peaks(
        100.0, [10.0, 20.0, 30.0], [5.0, 10.0, -1.0], FragmentationSettings(intensity_power=2.0)
    )
    np.testing.assert_array_equal(mzs, [10.0, 20.0])
    np.testing.assert_array_equal(weights, [0.25, 1.0])
    empty_mz, empty_weights = prepare_peaks(100.0, [99.6, 99.9], [1.0, 2.0])
    assert empty_mz.size == empty_weights.size == 0


@pytest.mark.parametrize("precursor", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_prepare_peaks_rejects_invalid_precursor(precursor: float) -> None:
    with pytest.raises(ValueError, match="precursor_mz"):
        prepare_peaks(precursor, [10.0], [1.0])


def test_prepare_peaks_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="lengths"):
        prepare_peaks(100.0, [10.0, 20.0], [1.0])


@pytest.mark.parametrize(
    ("adduct", "expected"),
    [(" [M+H]+ ", 1), ("[M-H]-", -1), ("M+H", 0), ("", 0), (None, 0)],
)
def test_polarity_of(adduct: str | None, expected: int) -> None:
    assert polarity_of(adduct) == expected


def test_whole_molecule_ion_and_polarity() -> None:
    table = fragment_table("CCO")
    assert table is not None
    whole = table.masses[table.costs == 0][0]
    protonated = np.asarray([whole + H - ELECTRON])
    deprotonated = np.asarray([whole - H + ELECTRON])
    settings = FragmentationSettings(
        positive_shifts=(1,), negative_shifts=(-1,), tolerance_da=1e-5, tolerance_ppm=0.0
    )
    weight = np.ones(1)
    assert score_spectrum(table, protonated, weight, 1, settings) == 1.0
    assert score_spectrum(table, protonated, weight, -1, settings) == 0.0
    assert score_spectrum(table, deprotonated, weight, -1, settings) == 1.0
    assert score_spectrum(table, protonated, weight, 0, settings) == 0.0
    assert score_spectrum(table, np.empty(0), np.empty(0), 1, settings) == 0.0


def test_score_uses_best_cost_and_peak_weights() -> None:
    table = FragmentTable(np.asarray([50.0, 100.0]), np.asarray([2, 0], dtype=np.int8))
    settings = FragmentationSettings(positive_shifts=(0,), tolerance_da=1e-5, tolerance_ppm=0.0)
    peaks = np.asarray([50.0 - ELECTRON, 100.0 - ELECTRON, 150.0])
    weights = np.asarray([3.0, 1.0, 2.0])
    assert score_spectrum(table, peaks[:1], weights[:1], 1, settings) == pytest.approx(0.6)
    assert score_spectrum(table, peaks, weights, 1, settings) == pytest.approx((3 * 0.6 + 1) / 6)
    overlapping = FragmentTable(np.asarray([50.0, 50.0]), np.asarray([2, 1], dtype=np.int8))
    assert score_spectrum(overlapping, peaks[:1], weights[:1], 1, settings) == 1.0


def test_da_and_ppm_tolerance_boundaries_are_inclusive() -> None:
    table = FragmentTable(np.asarray([100.0 + ELECTRON]), np.asarray([1], dtype=np.int8))
    weight = np.ones(1)
    da_settings = FragmentationSettings(positive_shifts=(0,), tolerance_da=0.125, tolerance_ppm=0.0)
    assert score_spectrum(table, np.asarray([100.125]), weight, 1, da_settings) == 1.0
    assert score_spectrum(table, np.asarray([100.125001]), weight, 1, da_settings) == 0.0
    ppm_settings = FragmentationSettings(positive_shifts=(0,), tolerance_da=0.0, tolerance_ppm=500000.0)
    assert score_spectrum(table, np.asarray([200.0]), weight, 1, ppm_settings) == 1.0
    assert score_spectrum(table, np.asarray([200.000001]), weight, 1, ppm_settings) == 0.0


def test_isomer_specific_one_bond_ion_discriminates() -> None:
    butanal = fragment_table("CCCC=O")
    butanone = fragment_table("CC(=O)CC")
    assert butanal is not None and butanone is not None
    periodic_table = Chem.GetPeriodicTable()
    cho = round(
        periodic_table.GetMostCommonIsotopeMass("C")
        + periodic_table.GetMostCommonIsotopeMass("O")
        + H,
        6,
    )
    assert butanal.costs[np.flatnonzero(butanal.masses == cho)[0]] == 1
    peak = np.asarray([cho + H - ELECTRON])
    weight = np.ones(1)
    assert score_spectrum(butanal, peak, weight, 1) > score_spectrum(butanone, peak, weight, 1)


_PERFORMANCE_SMILES = [
    "O=C(Nc1ccccc1)c1ccccc1",
    "O=C(Nc1ccc(O)cc1)c1ccccc1",
    "O=C(Nc1ccc(OC)cc1)c1ccccc1",
    "O=C(Nc1ccc(F)cc1)c1ccccc1",
    "O=C(Nc1ccc(Cl)cc1)c1ccccc1",
    "O=C(Nc1ccc(C)cc1)c1ccccc1",
    "O=C(Nc1ccc(C(=O)O)cc1)c1ccccc1",
    "O=C(Nc1cc(O)ccc1)c1ccc(O)cc1",
    "O=C(Nc1cc(OC)ccc1)c1ccc(OC)cc1",
    "O=C(Nc1ccc(Br)cc1)c1ccc(F)cc1",
    "O=c1cc(-c2ccccc2)oc2ccccc12",
    "O=c1cc(-c2ccc(O)cc2)oc2ccccc12",
    "O=c1cc(-c2ccc(OC)cc2)oc2ccccc12",
    "O=c1cc(-c2cc(O)cc(O)c2)oc2ccccc12",
    "O=c1cc(-c2ccccc2)oc2cc(O)ccc12",
    "O=c1cc(-c2ccccc2)oc2ccc(O)cc12",
    "O=c1c(O)c(-c2ccccc2)oc2ccccc12",
    "O=c1c(O)c(-c2ccc(O)cc2)oc2ccccc12",
    "O=c1cc(-c2ccc(F)cc2)oc2cc(OC)ccc12",
    "O=c1cc(-c2ccc(Cl)cc2)oc2cc(O)ccc12",
    "O=C(NCCc1c[nH]c2ccccc12)c1ccccc1",
    "O=C(NCCc1c[nH]c2ccccc12)c1ccc(O)cc1",
    "O=C(NCCc1c[nH]c2ccccc12)c1ccc(OC)cc1",
    "O=C(NCCc1c[nH]c2ccc(O)cc12)c1ccccc1",
    "O=C(NCCc1c[nH]c2ccccc12)c1ccc(F)cc1",
    "O=C(NCCc1c[nH]c2ccccc12)c1ccc(Cl)cc1",
    "O=C(NCCc1c[nH]c2ccccc12)c1cc(OC)ccc1",
    "O=C(NCCc1c[nH]c2ccccc12)c1cc(O)ccc1",
    "O=C(NCCc1c[nH]c2ccccc12)c1ccc(C)cc1",
    "O=C(NCCc1c[nH]c2ccccc12)c1ccc(C(=O)O)cc1",
    "O=C(/C=C/c1ccccc1)c1ccccc1",
    "O=C(/C=C/c1ccc(O)cc1)c1ccccc1",
    "O=C(/C=C/c1ccc(OC)cc1)c1ccccc1",
    "O=C(/C=C/c1ccc(F)cc1)c1ccccc1",
    "O=C(/C=C/c1ccc(Cl)cc1)c1ccccc1",
    "O=C(/C=C/c1cc(O)cc(O)c1)c1ccccc1",
    "O=C(/C=C/c1ccccc1)c1ccc(O)cc1",
    "O=C(/C=C/c1ccccc1)c1ccc(OC)cc1",
    "O=C(/C=C/c1ccc(O)cc1)c1ccc(O)cc1",
    "O=C(/C=C/c1ccc(Br)cc1)c1ccc(F)cc1",
    "O=S(=O)(Nc1ccccc1)c1ccccc1",
    "O=S(=O)(Nc1ccc(O)cc1)c1ccccc1",
    "O=S(=O)(Nc1ccc(OC)cc1)c1ccccc1",
    "O=S(=O)(Nc1ccc(F)cc1)c1ccccc1",
    "O=S(=O)(Nc1ccc(Cl)cc1)c1ccccc1",
    "O=S(=O)(Nc1ccc(C)cc1)c1ccccc1",
    "O=S(=O)(Nc1ccc(C(=O)O)cc1)c1ccccc1",
    "O=S(=O)(Nc1cc(O)ccc1)c1ccc(O)cc1",
    "O=S(=O)(Nc1cc(OC)ccc1)c1ccc(OC)cc1",
    "O=S(=O)(Nc1ccc(Br)cc1)c1ccc(F)cc1",
]


def test_median_fragment_table_performance(capsys: pytest.CaptureFixture[str]) -> None:
    assert len(_PERFORMANCE_SMILES) == 50
    assert len(set(_PERFORMANCE_SMILES)) == 50
    durations_ms = []
    for smiles in _PERFORMANCE_SMILES:
        mol = Chem.MolFromSmiles(smiles)
        assert mol is not None, smiles
        assert 15 <= mol.GetNumHeavyAtoms() <= 45, smiles
        start = perf_counter()
        table = fragment_table(smiles)
        durations_ms.append((perf_counter() - start) * 1000)
        assert table is not None
    measured_median = median(durations_ms)
    with capsys.disabled():
        print(f"fragment_table median: {measured_median:.3f} ms", flush=True)
    assert measured_median < 50.0
