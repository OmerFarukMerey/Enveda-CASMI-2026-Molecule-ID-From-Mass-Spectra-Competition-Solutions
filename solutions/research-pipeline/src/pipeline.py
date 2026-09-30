"""Molecule-level structure ranking for a submission: library search, then pool.

For each molecule (all spectra sharing a molecule_id):
1. Library: every spectrum is searched in the eligible training library with
   its own adduct and a precursor tolerance; a structure's score is its best
   cosine over the molecule's spectra.
2. Pool: every spectrum's neutral mass selects candidate structures within a
   ppm window from the pool (training structures that have at least one
   eligible library spectrum, plus COCONUT). First stage: structures supported
   by more of the molecule's spectra, then those with more eligible library
   spectra, then by key; at most pool_limit are kept.
3. Rerank the pool candidates (Stage D): fused = fragmentation + w_analog *
   analog + w_prior * prior, where fragmentation is the best MetFrag-lite score
   over the molecule's spectra (src/fragmentation.py), analog is the best analog
   propagation score (src/analogs.py; off without an analog index), and prior =
   1 - log1p(first-stage index) / log1p(candidate count). Unparseable candidates
   rank last. Weights were chosen on a tuning split (scripts/evaluate_fusion.py).
4. Fusion: library structures with cosine >= min_library_cosine first (by
   cosine), then reranked pool structures, then weaker library structures,
   until max_rank distinct structures under the official metric key
   (precomputed in the pool).

A molecule with no candidate from either source receives FILLER_SMILES so the
row stays valid; the count is reported.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pyarrow.parquet as pq

from src.adducts import neutral_mass
from src.analogs import AnalogIndex
from src.catalog import window
from src.fragmentation import FragmentTable, fragment_table, polarity_of, prepare_peaks, score_spectrum
from src.library_search import SPECTRUM_COLUMNS, gate_references, positive_float, selected_rows
from src.pool import Pool, load_pool
from src.spectral_search import PreparedSpectrum, prepare_spectrum, spectral_cosine

FILLER_SMILES = "C"


@dataclass(frozen=True, slots=True)
class QuerySpectrum:
    molecule_id: str
    adduct: str | None
    precursor_mz: float | None
    mzs: list[float] | None
    intensities: list[float] | None


@dataclass(frozen=True, slots=True)
class Settings:
    precursor_tolerance_ppm: float = 20.0
    pool_tolerance_ppm: float = 10.0
    fragment_tolerance_da: float = 0.02
    max_peaks: int = 100
    max_rank: int = 25
    min_library_cosine: float = 0.7
    pool_limit: int = 2000
    w_analog: float = 4.0
    w_prior: float = 0.25
    rerank: bool = True  # False keeps the first-stage pool order (no RDKit scoring)
    w_fp: float = 0.0  # weight of the standardized fingerprint-model score f·z (needs an FPNet directory)


LibraryHit = tuple[float, float, int, str]  # cosine, ppm error, library row, SMILES


def _prepared(query: QuerySpectrum, max_peaks: int) -> PreparedSpectrum | None:
    mz = positive_float(query.precursor_mz)
    if mz is None or query.mzs is None or query.intensities is None or len(query.mzs) != len(query.intensities):
        return None
    return prepare_spectrum(mz, query.mzs, query.intensities, max_peaks=max_peaks)


def library_candidates(
    queries: Sequence[QuerySpectrum], parquet: pq.ParquetFile,
    allowed: Callable[[int, str | None, str | None], bool], settings: Settings,
    key_counts: Counter[str],
) -> dict[str, dict[str, LibraryHit]]:
    """Best library hit per molecule and supplied inchikey14; fills key_counts
    with the number of eligible library rows per supplied key."""
    metadata = {i: (q.adduct or None, positive_float(q.precursor_mz)) for i, q in enumerate(queries)}
    spectra = {i: s for i, q in enumerate(queries) if (s := _prepared(q, settings.max_peaks)) is not None}
    gated, _ = gate_references(parquet, metadata, allowed, settings.precursor_tolerance_ppm, key_counts)
    best: dict[str, dict[str, LibraryHit]] = defaultdict(dict)
    for row, (smiles, mzs, intensities) in selected_rows(parquet, set(gated), SPECTRUM_COLUMNS):
        reference = gated[row]
        key = reference.supplied_key
        if not key or not isinstance(smiles, str) or not smiles or mzs is None or intensities is None:
            continue
        if len(mzs) != len(intensities):
            continue
        reference_spectrum = prepare_spectrum(reference.precursor_mz, mzs, intensities, max_peaks=settings.max_peaks)
        for query_id, ppm_error in reference.matches:
            spectrum = spectra.get(query_id)
            if spectrum is None:
                continue
            score = spectral_cosine(spectrum, reference_spectrum, tolerance_da=settings.fragment_tolerance_da)
            molecule = queries[query_id].molecule_id
            current = best[molecule].get(key)
            if current is None or (-score, ppm_error, row) < (-current[0], current[1], current[2]):
                best[molecule][key] = (score, ppm_error, row, smiles)
    return best


PoolItem = tuple[str, str, int]  # official key, SMILES, representative pool row


def pool_candidates(
    queries: Sequence[QuerySpectrum], pool: Pool, library_counts: np.ndarray, settings: Settings, limit: int,
) -> tuple[dict[str, list[PoolItem]], int]:
    """Ranked (official key, SMILES, pool row) candidates per molecule, and the count
    of spectra whose adduct or precursor could not give a neutral mass.

    A pool row is eligible if it is a COCONUT structure or a training structure
    with at least one eligible library spectrum (library_counts > 0).
    """
    eligible = pool.coconut | (library_counts > 0)
    by_molecule: dict[str, list[tuple[int, int]]] = defaultdict(list)
    unsupported = 0
    for query in queries:
        mz = positive_float(query.precursor_mz)
        try:
            mass = neutral_mass(mz, query.adduct or "") if mz is not None else None
        except ValueError:
            mass = None
        if mass is None:
            unsupported += 1
            continue
        low, high = window(pool.mass, mass, settings.pool_tolerance_ppm)
        if high > low:
            by_molecule[query.molecule_id].append((low, high))

    result: dict[str, list[PoolItem]] = {}
    for molecule, windows in by_molecule.items():
        rows = np.concatenate([np.arange(low, high) for low, high in windows])
        spectrum = np.concatenate([np.full(high - low, number) for number, (low, high) in enumerate(windows)])
        keep = eligible[rows]
        rows, spectrum = rows[keep], spectrum[keep]
        if not rows.size:
            continue
        keys, inverse = np.unique(pool.canonical14[rows], return_inverse=True)
        pairs = np.unique(inverse.astype(np.int64) * len(windows) + spectrum)
        support = np.bincount(pairs // len(windows), minlength=keys.size)
        counts = library_counts[rows]
        best_count = np.zeros(keys.size, dtype=np.int64)
        np.maximum.at(best_count, inverse, counts)
        # Representative row per key: most library spectra, then smallest standard key.
        order = np.lexsort((pool.key14[rows], -counts))
        _, first = np.unique(inverse[order], return_index=True)
        representative = rows[order[first]]
        chosen = np.lexsort((keys, -best_count, -support))[:limit]
        result[molecule] = [(str(keys[k]), str(pool.smiles[representative[k]]), int(representative[k]))
                            for k in chosen]
    return result, unsupported


@lru_cache(maxsize=200_000)
def _fragments(smiles: str) -> FragmentTable | None:
    return fragment_table(smiles)


def rerank(
    spectra: Sequence[QuerySpectrum], items: list[PoolItem], settings: Settings,
    analog_index: AnalogIndex | None, fp_score: np.ndarray | None = None,
) -> list[PoolItem]:
    """Order one molecule's pool candidates by the fused fragmentation/analog/fingerprint/prior score.

    ``fp_score`` (one value per item) is standardized within the molecule's candidates before weighting.
    """
    if not items:
        return items
    smiles = [smiles for _, smiles, _ in items]
    tables = [_fragments(value) for value in smiles]
    frag = np.array([0.0 if table is not None else -1.0 for table in tables])
    analog = np.zeros(len(items))
    for spectrum in spectra:
        mz = positive_float(spectrum.precursor_mz)
        if mz is None or spectrum.mzs is None or spectrum.intensities is None:
            continue
        if len(spectrum.mzs) != len(spectrum.intensities):
            continue
        peaks_mz, peaks_weight = prepare_peaks(mz, spectrum.mzs, spectrum.intensities)
        polarity = polarity_of(spectrum.adduct)
        for index, table in enumerate(tables):
            if table is not None:
                frag[index] = max(frag[index], score_spectrum(table, peaks_mz, peaks_weight, polarity))
        if analog_index is not None and settings.w_analog:
            analogs = analog_index.analogs(mz, spectrum.adduct, spectrum.mzs, spectrum.intensities)
            if analogs:
                analog = np.maximum(analog, np.asarray(analog_index.score_candidates(analogs, smiles)))
    position = np.arange(len(items))
    prior = 1.0 - np.log1p(position) / np.log1p(len(items))
    fused = frag + settings.w_analog * analog + settings.w_prior * prior
    if fp_score is not None and settings.w_fp:
        spread = float(fp_score.std())
        fused = fused + settings.w_fp * ((fp_score - fp_score.mean()) / spread if spread > 0 else 0.0)
    fused = np.where(frag < 0, -np.inf, fused)
    return [items[index] for index in np.lexsort((position, -fused))]


def fuse(
    library: dict[str, LibraryHit], pool: list[PoolItem], settings: Settings,
) -> list[str]:
    """Strong library hits, then pool, then weak library hits; distinct official keys.

    ``library`` must already be keyed by official key.
    """
    hits = sorted(((-h[0], h[1], h[2], key, h[3]) for key, h in library.items()))
    strong = [(key, smiles) for negative, _, _, key, smiles in hits if -negative >= settings.min_library_cosine]
    weak = [(key, smiles) for negative, _, _, key, smiles in hits if -negative < settings.min_library_cosine]
    guesses: list[str] = []
    seen: set[str] = set()
    for key, smiles in [*strong, *((key, smiles) for key, smiles, _ in pool), *weak]:
        if key in seen or not smiles:
            continue
        seen.add(key)
        guesses.append(smiles)
        if len(guesses) == settings.max_rank:
            break
    return guesses


def _by_official_key(hits: dict[str, LibraryHit], canonical_of: dict[str, str]) -> dict[str, LibraryHit]:
    """Merge library hits whose supplied keys share an official key; keep the best."""
    merged: dict[str, LibraryHit] = {}
    for key, hit in hits.items():
        official = canonical_of.get(key, key)
        current = merged.get(official)
        if current is None or (-hit[0], hit[1], hit[2]) < (-current[0], current[1], current[2]):
            merged[official] = hit
    return merged


def predict(
    queries: Sequence[QuerySpectrum], train: Path, pool_path: Path,
    *, allowed: Callable[[int, str | None, str | None], bool] | None = None,
    analog_index: Path | None = None,
    fpnet: Path | None = None,
    settings: Settings = Settings(),
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Return up to max_rank SMILES per molecule_id (first-seen order) and run counts."""
    if not 1 <= settings.max_rank <= 25:
        raise ValueError("max_rank must be in 1..25")
    parquet = pq.ParquetFile(train)
    key_counts: Counter[str] = Counter()
    library = library_candidates(
        queries, parquet, allowed or (lambda _row, supplied, _source: bool(supplied)), settings, key_counts,
    )
    pool = load_pool(pool_path)
    library_counts = np.fromiter((key_counts.get(key, 0) for key in pool.key14.tolist()),
                                 dtype=np.int64, count=pool.key14.size)
    ranked, unsupported = pool_candidates(queries, pool, library_counts, settings, limit=settings.pool_limit)
    index = AnalogIndex.load(analog_index) if settings.rerank and analog_index is not None else None
    spectra_of: dict[str, list[QuerySpectrum]] = defaultdict(list)
    for query in queries:
        spectra_of[query.molecule_id].append(query)
    canonical_of = pool.canonical_of_key()
    # Fingerprint channel: mean logits over each molecule's spectra, scored against pool fingerprints.
    mean_logits: dict[str, np.ndarray] = {}
    pool_fps: np.ndarray | None = None
    if settings.rerank and settings.w_fp and fpnet is not None:
        from src.fpnet import FPNetPredictor

        logits = FPNetPredictor.load(fpnet).logits(
            [(q.precursor_mz, q.adduct, q.mzs, q.intensities) for q in queries])
        grouped: dict[str, list[np.ndarray]] = defaultdict(list)
        for query, row in zip(queries, logits):
            if row.any():
                grouped[query.molecule_id].append(row)
        mean_logits = {molecule: np.mean(rows, axis=0) for molecule, rows in grouped.items()}
        pool_fps = np.load(pool_path.with_name("fingerprints.npy"), mmap_mode="r")

    molecules = list(dict.fromkeys(query.molecule_id for query in queries))
    predictions: dict[str, list[str]] = {}
    stats = {
        "molecules": len(molecules), "spectra": len(queries),
        "spectra_without_neutral_mass": unsupported,
        "pool_rows": int(pool.mass.size),
        "pool_rows_eligible": int((pool.coconut | (library_counts > 0)).sum()),
        "molecules_with_strong_library_hit": 0, "molecules_with_library_hit": 0,
        "molecules_with_pool_candidates": 0, "molecules_with_filler_only": 0,
    }
    for molecule in molecules:
        hits = _by_official_key(library.get(molecule, {}), canonical_of)
        pool_items = ranked.get(molecule, [])
        if settings.rerank:
            fp_score = None
            if pool_fps is not None and molecule in mean_logits and pool_items:
                from src.fpnet import fp_scores

                rows = np.array([row for _, _, row in pool_items])
                fp_score = fp_scores(mean_logits[molecule], np.asarray(pool_fps[rows])).astype(np.float64)
            pool_items = rerank(spectra_of[molecule], pool_items, settings, index, fp_score)
        stats["molecules_with_library_hit"] += bool(hits)
        stats["molecules_with_strong_library_hit"] += any(h[0] >= settings.min_library_cosine for h in hits.values())
        stats["molecules_with_pool_candidates"] += bool(pool_items)
        guesses = fuse(hits, pool_items, settings)
        if not guesses:
            stats["molecules_with_filler_only"] += 1
            guesses = [FILLER_SMILES]
        predictions[molecule] = guesses
    return predictions, stats
