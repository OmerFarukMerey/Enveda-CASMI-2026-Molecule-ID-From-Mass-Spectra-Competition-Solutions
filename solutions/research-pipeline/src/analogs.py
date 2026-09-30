"""Mass-shift-aware spectral analog retrieval and structure propagation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import logging
from math import isfinite, sqrt
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse

from src.adducts import neutral_mass
from src.library_search import METADATA_COLUMNS, positive_float, selected_rows


@dataclass(frozen=True, slots=True)
class AnalogSettings:
    bin_width: float = 0.01
    max_peaks: int = 50
    precursor_exclusion_da: float = 0.5
    max_mass_shift: float = 200.0
    top_analogs: int = 100
    power: float = 4.0
    fp_radius: int = 2
    fp_bits: int = 2048


_COUNT = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)
_COLUMNS = [*METADATA_COLUMNS, "instrument_type", "ms2_mzs", "ms2_normalized_intensities",
            "normalized_smiles"]


def _clean(
    precursor: float, mzs: Sequence[object] | None, intensities: Sequence[object] | None,
    settings: AnalogSettings,
) -> list[tuple[float, float]]:
    if mzs is None or intensities is None or len(mzs) != len(intensities):
        return []
    limit = precursor - settings.precursor_exclusion_da
    peaks: list[tuple[float, float, int]] = []
    for index, (raw_mz, raw_intensity) in enumerate(zip(mzs, intensities)):
        mz, intensity = positive_float(raw_mz), positive_float(raw_intensity)
        if mz is not None and intensity is not None and mz <= limit:
            peaks.append((intensity, mz, index))
    peaks.sort(key=lambda peak: (-peak[0], peak[1], peak[2]))
    return [(mz, intensity) for intensity, mz, _ in peaks[:settings.max_peaks]]


def _bins(
    peaks: list[tuple[float, float]], precursor: float, settings: AnalogSettings, loss: bool,
) -> tuple[list[int], list[float]]:
    values: dict[int, float] = {}
    for mz, intensity in peaks:
        coordinate = precursor - mz if loss else mz
        bin_id = round(coordinate / settings.bin_width)
        values[bin_id] = values.get(bin_id, 0.0) + sqrt(intensity)
    norm = sqrt(sum(value * value for value in values.values()))
    return list(values), [value / norm for value in values.values()]


def _fingerprint(smiles: str, radius: int, bits: int) -> bytes | None:
    rdBase.DisableLog("rdApp.error")
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=bits)
            return DataStructs.BitVectToBinaryText(generator.GetFingerprint(mol))
    except (TypeError, ValueError, RuntimeError):
        pass
    return None


def _fingerprint_chunk(job: tuple[list[str], int, int]) -> list[bytes]:
    smiles, radius, bits = job
    return [_fingerprint(item, radius, bits) or bytes(bits // 8) for item in smiles]


def _matrix(
    rows: list[list[int]], weights: list[list[float]], count: int,
) -> sparse.csr_matrix:
    lengths = np.fromiter((len(row) for row in rows), dtype=np.int32, count=len(rows))
    indptr = np.empty(len(rows) + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(lengths, out=indptr[1:])
    indices = np.fromiter((column for row in rows for column in row), dtype=np.int32,
                          count=int(indptr[-1]))
    data = np.fromiter((value for row in weights for value in row), dtype=np.float32,
                       count=int(indptr[-1]))
    return sparse.csr_matrix((data, indices, indptr), shape=(len(rows), count))


class AnalogIndex:
    """One spectrum per structure and polarity, with two sparse spectral views."""

    def __init__(
        self, settings: AnalogSettings, fragments: sparse.csr_matrix,
        losses: sparse.csr_matrix, masses: np.ndarray, polarities: np.ndarray,
        structure_ids: np.ndarray, keys: list[str], smiles: list[str],
        fingerprints: np.ndarray, build_seconds: float = 0.0,
        representative_rows: list[int] | None = None,
    ) -> None:
        self.settings = settings
        self.fragments = fragments
        self.losses = losses
        self.masses = masses
        self.polarities = polarities
        self.structure_ids = structure_ids
        self.keys = keys
        self.smiles = smiles
        self.fingerprints = fingerprints
        self.fp_counts = _COUNT[fingerprints].sum(axis=1, dtype=np.int32)
        self.build_seconds = build_seconds
        self.representative_rows = representative_rows or []
        self._mass_order: dict[str, np.ndarray] = {}
        self._sorted_masses: dict[str, np.ndarray] = {}
        for polarity in ("+", "-"):
            order = np.flatnonzero(polarities == polarity)
            order = order[np.argsort(masses[order], kind="stable")]
            self._mass_order[polarity] = order
            self._sorted_masses[polarity] = masses[order]

    @classmethod
    def build(
        cls, train: Path, allowed: Callable[[int, str | None, str | None], bool],
        settings: AnalogSettings = AnalogSettings(), workers: int | None = None,
    ) -> AnalogIndex:
        """Select representatives, then read only their complete spectra."""
        started = perf_counter()
        if (not isfinite(settings.bin_width) or settings.bin_width <= 0 or
            settings.max_peaks < 3 or settings.fp_bits <= 0 or settings.fp_bits % 8 or
            settings.top_analogs < 1 or settings.fp_radius < 0 or
            not isfinite(settings.max_mass_shift) or settings.max_mass_shift < 0 or
            not isfinite(settings.power) or settings.power <= 0 or
            not isfinite(settings.precursor_exclusion_da) or settings.precursor_exclusion_da < 0):
            raise ValueError("Invalid analog settings")
        worker_count = (os.cpu_count() or 1) if workers is None else workers
        if worker_count < 1:
            raise ValueError("workers must be positive")
        parquet = pq.ParquetFile(train)
        missing = set(_COLUMNS) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing training columns: {sorted(missing)}")
        # Keep one row index and its preference tuple, rather than every spectrum.
        chosen: dict[tuple[str, str], tuple[tuple[int, int, int], int, float]] = {}
        smiles_by_key: dict[str, str] = {}
        offset = 0
        for batch in parquet.iter_batches(columns=_COLUMNS, batch_size=1024, use_threads=False):
            sources, keys, adducts, precursors, instruments, mz_arrays, intensity_arrays, smiles = (
                batch.column(i) for i in range(len(_COLUMNS))
            )
            for local in range(batch.num_rows):
                row = offset + local
                key = keys[local].as_py()
                source = sources[local].as_py()
                if not allowed(row, key, source) or not isinstance(key, str) or not key:
                    continue
                supplied_smiles = smiles[local].as_py()
                if key not in smiles_by_key and isinstance(supplied_smiles, str) and supplied_smiles:
                    smiles_by_key[key] = supplied_smiles
                adduct = adducts[local].as_py()
                precursor = positive_float(precursors[local].as_py())
                if precursor is None or not isinstance(adduct, str):
                    continue
                try:
                    mass = neutral_mass(precursor, adduct)
                except (ValueError, TypeError, OverflowError):
                    continue
                peaks = _clean(precursor, mz_arrays[local].as_py(),
                               intensity_arrays[local].as_py(), settings)
                if len(peaks) < 3:
                    continue
                instrument = instruments[local].as_py()
                tof = isinstance(instrument, str) and "tof" in instrument.lower()
                preference = (int(tof), len(peaks), -row)
                identity = (key, adduct[-1])
                previous = chosen.get(identity)
                if previous is None or preference > previous[0]:
                    chosen[identity] = (preference, row, mass)
            offset += batch.num_rows
        if offset != parquet.metadata.num_rows:
            raise ValueError("Training parquet changed during analog selection")

        keys = list(dict.fromkeys(key for key, _ in chosen))
        key_to_id = {key: index for index, key in enumerate(keys)}
        smiles_list = [smiles_by_key.get(key, "") for key in keys]
        representatives = sorted(
            ((row, key_to_id[key], polarity, mass)
             for (key, polarity), (_, row, mass) in chosen.items()),
        )
        row_map = {row: (sid, polarity, mass) for row, sid, polarity, mass in representatives}
        frag_rows: list[list[int]] = []
        frag_weights: list[list[float]] = []
        loss_rows: list[list[int]] = []
        loss_weights: list[list[float]] = []
        masses: list[float] = []
        polarities: list[str] = []
        structure_ids: list[int] = []
        representative_rows: list[int] = []
        for row, values in selected_rows(parquet, set(row_map), _COLUMNS):
            precursor = positive_float(values[3])
            if precursor is None:
                raise ValueError("Selected analog has invalid precursor")
            peaks = _clean(precursor, values[5], values[6], settings)
            fragment_bins, fragment_values = _bins(peaks, precursor, settings, False)
            loss_bins, loss_values = _bins(peaks, precursor, settings, True)
            frag_rows.append(fragment_bins)
            frag_weights.append(fragment_values)
            loss_rows.append(loss_bins)
            loss_weights.append(loss_values)
            sid, polarity, mass = row_map[row]
            structure_ids.append(sid)
            polarities.append(polarity)
            masses.append(mass)
            representative_rows.append(row)
        if len(representative_rows) != len(representatives):
            raise ValueError("Training parquet changed during analog vectorization")
        fragments = _matrix(frag_rows, frag_weights,
                            max((max(row) for row in frag_rows if row), default=-1) + 1)
        losses = _matrix(loss_rows, loss_weights,
                         max((max(row) for row in loss_rows if row), default=-1) + 1)

        chunks = [smiles_list[start:start + 2048] for start in range(0, len(keys), 2048)]
        jobs = [(chunk, settings.fp_radius, settings.fp_bits) for chunk in chunks]
        if worker_count == 1 or len(jobs) < 2:
            packed = [item for job in jobs for item in _fingerprint_chunk(job)]
        else:
            with ProcessPoolExecutor(max_workers=worker_count) as executor:
                packed = [item for result in executor.map(_fingerprint_chunk, jobs) for item in result]
        fingerprints = np.frombuffer(b"".join(packed), dtype=np.uint8).reshape(
            len(keys), settings.fp_bits // 8,
        ).copy()
        elapsed = perf_counter() - started
        logging.info("Built analog index: %d representatives, %d structures in %.1f s",
                     len(representative_rows), len(keys), elapsed)
        return cls(settings, fragments, losses, np.asarray(masses, dtype=np.float64),
                   np.asarray(polarities, dtype="U1"), np.asarray(structure_ids, dtype=np.int32),
                   keys, smiles_list, fingerprints, elapsed, representative_rows)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(directory / "fragments.npz", self.fragments)
        sparse.save_npz(directory / "losses.npz", self.losses)
        np.savez(directory / "arrays.npz", masses=self.masses, polarities=self.polarities,
                 structure_ids=self.structure_ids, fingerprints=self.fingerprints,
                 representative_rows=np.asarray(self.representative_rows, dtype=np.int64))
        (directory / "metadata.json").write_text(json.dumps({
            "settings": asdict(self.settings), "keys": self.keys, "smiles": self.smiles,
            "build_seconds": self.build_seconds,
        }) + "\n")

    @classmethod
    def load(cls, directory: Path) -> AnalogIndex:
        metadata = json.loads((directory / "metadata.json").read_text())
        with np.load(directory / "arrays.npz", allow_pickle=False) as arrays:
            return cls(AnalogSettings(**metadata["settings"]),
                       sparse.load_npz(directory / "fragments.npz"),
                       sparse.load_npz(directory / "losses.npz"),
                       arrays["masses"], arrays["polarities"], arrays["structure_ids"],
                       metadata["keys"], metadata["smiles"], arrays["fingerprints"],
                       metadata["build_seconds"], arrays["representative_rows"].tolist())

    def analogs(
        self, precursor_mz: float, adduct: str | None, mzs: Sequence[object] | None,
        intensities: Sequence[object] | None, exclude_keys: frozenset[str] = frozenset(),
    ) -> list[tuple[int, float]]:
        precursor = positive_float(precursor_mz)
        if precursor is None or not isinstance(adduct, str):
            return []
        try:
            mass = neutral_mass(precursor, adduct)
        except (ValueError, TypeError, OverflowError):
            return []
        peaks = _clean(precursor, mzs, intensities, self.settings)
        if len(peaks) < 3:
            return []
        polarity = adduct[-1]
        sorted_masses = self._sorted_masses[polarity]
        lo = int(np.searchsorted(sorted_masses, mass - self.settings.max_mass_shift, side="left"))
        hi = int(np.searchsorted(sorted_masses, mass + self.settings.max_mass_shift, side="right"))
        rows = self._mass_order[polarity][lo:hi]
        if exclude_keys:
            excluded_ids = {sid for sid, key in enumerate(self.keys) if key in exclude_keys}
            if excluded_ids:
                rows = rows[~np.isin(self.structure_ids[rows], list(excluded_ids))]
        if not len(rows):
            return []
        fragment_bins, fragment_values = _bins(peaks, precursor, self.settings, False)
        loss_bins, loss_values = _bins(peaks, precursor, self.settings, True)
        fragment_query = sparse.csr_matrix(
            (fragment_values, ([0] * len(fragment_bins), fragment_bins)),
            shape=(1, max(self.fragments.shape[1], max(fragment_bins, default=-1) + 1)),
        )[:, :self.fragments.shape[1]]
        loss_query = sparse.csr_matrix(
            (loss_values, ([0] * len(loss_bins), loss_bins)),
            shape=(1, max(self.losses.shape[1], max(loss_bins, default=-1) + 1)),
        )[:, :self.losses.shape[1]]
        fragment_scores = np.asarray((self.fragments[rows] @ fragment_query.T).toarray()).ravel()
        loss_scores = np.asarray((self.losses[rows] @ loss_query.T).toarray()).ravel()
        similarities = np.maximum(fragment_scores, loss_scores)
        positive = np.flatnonzero(similarities > 0)
        if not len(positive):
            return []
        ids = self.structure_ids[rows[positive]]
        order = np.lexsort((ids, -similarities[positive]))[:self.settings.top_analogs]
        return [(int(ids[index]), float(min(1.0, similarities[positive[index]]))) for index in order]

    def score_candidates(
        self, analogs: list[tuple[int, float]], candidate_smiles: list[str],
    ) -> list[float]:
        analog_ids = np.asarray([sid for sid, _ in analogs], dtype=np.intp)
        weights = np.asarray([similarity ** self.settings.power for _, similarity in analogs])
        reference_bits = self.fingerprints[analog_ids]
        reference_counts = self.fp_counts[analog_ids]
        scores: list[float] = []
        cache: dict[str, float] = {}
        for smiles in candidate_smiles:
            if smiles in cache:
                scores.append(cache[smiles])
                continue
            packed = _fingerprint(smiles, self.settings.fp_radius, self.settings.fp_bits)
            if packed is None:
                score = -1.0
            elif not len(analog_ids):
                score = 0.0
            else:
                bits = np.frombuffer(packed, dtype=np.uint8)
                intersections = _COUNT[np.bitwise_and(reference_bits, bits)].sum(axis=1)
                unions = reference_counts + int(_COUNT[bits].sum()) - intersections
                tanimoto = np.divide(intersections, unions, out=np.zeros(len(unions), dtype=float),
                                     where=unions != 0)
                score = float(np.max(weights * tanimoto))
            cache[smiles] = score
            scores.append(score)
        return scores
