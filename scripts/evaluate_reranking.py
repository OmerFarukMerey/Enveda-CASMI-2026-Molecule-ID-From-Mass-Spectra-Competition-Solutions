"""Evaluate candidate-only reranking on fixed validation proxy panels.

The output contains aggregates only. Candidate lists and results belong under data/.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import TYPE_CHECKING, Callable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_validation import check_manifest, class1_library_filter
from src.adducts import neutral_mass
from src.catalog import fetch_smiles, load_catalog, rank_candidates, window
from src.library_search import gate_references, selected_rows
from src.metric import canonicalize_smiles_to_ik14, evaluate
from src.pool import load_pool

if TYPE_CHECKING:
    from src.fragmentation import FragmentTable

COLUMNS = ["ingest_lib", "inchikey14", "adduct", "precursor_mz", "ms2_mzs",
           "ms2_normalized_intensities", "normalized_smiles"]
CURVE_POINTS = (25, 100, 250, 500, 1000, 2000)
SCOPE = "Proxy panels without library search; not a hidden-test estimate."
Scorer = Callable[[list[str], float, list[float], list[float], str | None], list[float]]


def _under_data(path: Path) -> None:
    if "data" not in path.resolve().parts:
        raise ValueError("Private evaluation files must be placed under data/")


def _panel_entries(manifest: dict, holdout_sample: int) -> dict[int, tuple[str, dict, set[str]]]:
    """Select fixed panels before reading any spectra from the training parquet."""
    entries: dict[int, tuple[str, dict, set[str]]] = {}
    for pair in manifest["class1_single_spectrum"]:
        query = pair["query"]
        entries[query["row_index"]] = ("np", query, set(pair["identity_aliases"]))
    for source in ("gnps", "riken"):
        subset = (entry for entry in manifest["structure_holdout"] if entry["query"]["source"] == source)
        chosen = sorted(
            subset,
            key=lambda entry: (
                hashlib.sha256(f"{manifest['seed']}:{entry['query']['row_index']}".encode()).digest(),
                entry["query"]["row_index"],
            ),
        )[:holdout_sample // 2]
        for entry in chosen:
            query = entry["query"]
            entries[query["row_index"]] = ("holdout", query, set(entry["identity_aliases"]))
    return entries


@lru_cache(maxsize=200_000)
def _fragment_table_cached(smiles: str) -> FragmentTable | None:
    from src.fragmentation import FragmentationSettings, fragment_table

    return fragment_table(smiles, FragmentationSettings())


def fragmentation_scorer(
    smiles: list[str], precursor_mz: float, mzs: list[float],
    intensities: list[float], adduct: str | None,
) -> list[float]:
    """Score one query, sharing a bounded structure table cache within each worker."""
    from src.fragmentation import FragmentationSettings, polarity_of, prepare_peaks, score_spectrum

    settings = FragmentationSettings()
    peaks_mz, peaks_weight = prepare_peaks(precursor_mz, mzs, intensities, settings)
    polarity = polarity_of(adduct)
    scores: list[float] = []
    for candidate in smiles:
        table = _fragment_table_cached(candidate) if candidate else None
        scores.append(
            -1.0 if table is None else float(score_spectrum(
                table, peaks_mz, peaks_weight, polarity, settings,
            ))
        )
    return scores


def _score_job(job: tuple[Scorer, list[str], float, list[float], list[float], str | None]) -> list[float]:
    scorer, smiles, precursor, mzs, intensities, adduct = job
    return scorer(smiles, precursor, mzs, intensities, adduct)


def _cache_paths(
    cache_dir: Path, source: str, k: int, holdout_sample: int, seed: int, tolerance_ppm: float,
) -> tuple[Path, Path]:
    parameters = [source, k, holdout_sample, seed, tolerance_ppm]
    digest = hashlib.sha256(json.dumps(parameters, separators=(",", ":")).encode()).hexdigest()[:20]
    stem = cache_dir / f"reranking_{source}_{digest}"
    return stem.with_suffix(".parquet"), stem.with_suffix(".json")


def _generate_candidates(
    source: str, queries: dict[int, dict], train_parquet: pq.ParquetFile, manifest: dict,
    catalog_path: Path, smiles_path: Path, pool_path: Path, k: int, tolerance_ppm: float,
) -> tuple[dict[int, list[tuple[str, str]]], dict[int, int | None], int]:
    candidates: dict[int, list[tuple[str, str]]] = {row: [] for row in queries}
    ranks: dict[int, int | None] = {row: None for row in queries}
    masses: dict[int, float] = {}
    unsupported = 0
    for row, query in queries.items():
        try:
            masses[row] = neutral_mass(query["precursor_mz"], query["adduct"])
        except (TypeError, ValueError, OverflowError):
            unsupported += 1

    if source == "pubchem":
        catalog = load_catalog(catalog_path)
        pending: dict[int, list[tuple[int, str]]] = {}
        wanted_cids: set[int] = set()
        for row, mass in masses.items():
            lo, hi = window(catalog["mass"], mass, tolerance_ppm)
            keys = catalog["key14"][lo:hi]
            if not len(keys):
                continue
            order = rank_candidates(
                keys, catalog["cid"][lo:hi], catalog["pmid_count"][lo:hi],
                catalog["coconut"][lo:hi], prior="pmid", limit=int(np.unique(keys).size),
            )
            selected: list[tuple[int, str]] = []
            for position, offset in enumerate(order, 1):
                index = lo + int(offset)
                key = bytes(catalog["key14"][index]).decode("ascii")
                if ranks[row] is None and key in queries[row]["aliases"]:
                    ranks[row] = position
                if position <= k:
                    cid = int(catalog["cid"][index])
                    selected.append((cid, key))
                    wanted_cids.add(cid)
            pending[row] = selected
        # CID-SMILES is large: stream it once for the union of all retained CIDs.
        smiles = fetch_smiles(smiles_path, wanted_cids)
        for row, selected in pending.items():
            candidates[row] = [(smiles.get(cid, ""), key) for cid, key in selected]
    else:
        counts: Counter[str] = Counter()
        gate_references(
            train_parquet, {}, class1_library_filter(manifest), tolerance_ppm, counts,
        )
        pool = load_pool(pool_path)
        eligible = pool.coconut | np.asarray([counts[key] > 0 for key in pool.key14], dtype=bool)
        for row, mass in masses.items():
            lo, hi = window(pool.mass, mass, tolerance_ppm)
            representatives: dict[str, int] = {}
            for index in range(lo, hi):
                if not eligible[index]:
                    continue
                canonical = str(pool.canonical14[index])
                previous = representatives.get(canonical)
                if previous is None or (
                    -counts[str(pool.key14[index])], str(pool.key14[index]), index
                ) < (
                    -counts[str(pool.key14[previous])], str(pool.key14[previous]), previous
                ):
                    representatives[canonical] = index
            order = sorted(representatives.values(), key=lambda i: (
                -counts[str(pool.key14[i])], str(pool.canonical14[i]),
            ))
            for position, index in enumerate(order, 1):
                key, canonical = str(pool.key14[index]), str(pool.canonical14[index])
                if ranks[row] is None and (key in queries[row]["aliases"] or canonical in queries[row]["aliases"]):
                    ranks[row] = position
                if position <= k:
                    candidates[row].append((str(pool.smiles[index]), key))
    return candidates, ranks, unsupported


def _load_or_build_candidates(
    source: str, queries: dict[int, dict], train_parquet: pq.ParquetFile, manifest: dict,
    catalog: Path, smiles: Path, pool: Path, cache_dir: Path, k: int,
    holdout_sample: int, tolerance_ppm: float,
) -> tuple[dict[int, list[tuple[str, str]]], dict[int, int | None], int, bool]:
    cache_file, metadata_file = _cache_paths(
        cache_dir, source, k, holdout_sample, manifest["seed"], tolerance_ppm,
    )
    if cache_file.exists() and metadata_file.exists():
        metadata = json.loads(metadata_file.read_text())
        if set(metadata["ranks"]) == {str(row) for row in queries}:
            candidates: dict[int, list[tuple[str, str]]] = {row: [] for row in queries}
            cached_rows = pq.read_table(cache_file).to_pylist()
            for item in sorted(cached_rows, key=lambda item: (item["query_row"], item["position"])):
                candidates[item["query_row"]].append((item["smiles"], item["key"]))
            return candidates, {int(row): rank for row, rank in metadata["ranks"].items()}, metadata["unsupported_mass"], True

    candidates, ranks, unsupported = _generate_candidates(
        source, queries, train_parquet, manifest, catalog, smiles, pool, k, tolerance_ppm,
    )
    records = {
        "panel": [], "query_row": [], "position": [], "smiles": [], "key": [],
    }
    for row, items in candidates.items():
        for position, (candidate_smiles, key) in enumerate(items, 1):
            records["panel"].append(queries[row]["panel"])
            records["query_row"].append(row)
            records["position"].append(position)
            records["smiles"].append(candidate_smiles)
            records["key"].append(key)
    cache_dir.mkdir(parents=True, exist_ok=True)
    table = pa.table({
        "panel": pa.array(records["panel"], type=pa.string()),
        "query_row": pa.array(records["query_row"], type=pa.int64()),
        "position": pa.array(records["position"], type=pa.int32()),
        "smiles": pa.array(records["smiles"], type=pa.string()),
        "key": pa.array(records["key"], type=pa.string()),
    })
    pq.write_table(table, cache_file)
    metadata_file.write_text(json.dumps({"ranks": ranks, "unsupported_mass": unsupported}, sort_keys=True) + "\n")
    return candidates, ranks, unsupported, False


@lru_cache(maxsize=200_000)
def _official_key(smiles: str) -> str | None:
    return canonicalize_smiles_to_ik14(smiles)


def _prediction(items: list[tuple[str, str]], order: list[int]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for index in order:
        smiles = items[index][0]
        key = _official_key(smiles)
        if key is None or key in seen:
            continue
        seen.add(key)
        result.append(smiles)
        if len(result) == 25:
            break
    return result


def _metrics(ids: list[str], ranks: dict[str, float]) -> dict[str, float | int]:
    count = len(ids)
    return {
        "count": count,
        "candidate_recall_at_25": sum(ranks[i] > 0 for i in ids) / count if count else 0.0,
        "top1": sum(ranks[i] == 1.0 for i in ids) / count if count else 0.0,
        "mrr_at_25": sum(ranks[i] for i in ids) / count if count else 0.0,
    }


def _within_rank(rank: int | None, point: int) -> bool:
    return rank is not None and rank <= point


def run(
    train: Path = Path("data/raw/train.parquet"),
    manifest_path: Path = Path("data/analysis/validation.json"),
    catalog: Path = Path("data/catalog/pubchem-2026-09-27"),
    smiles: Path = Path("data/external/pubchem-2026-09-27/CID-SMILES.gz"),
    pool: Path = Path("data/pool/train-coconut-2026-09/pool.parquet"),
    cache_dir: Path = Path("data/stage_d/cache"),
    output: Path | None = None,
    source: str = "pubchem",
    k: int | None = None,
    holdout_sample: int = 1000,
    workers: int | None = None,
    tolerance_ppm: float = 10.0,
    scorer: Scorer | None = None,
    scores_output: Path | None = None,
) -> dict:
    started = perf_counter()
    if source not in ("pubchem", "pool"):
        raise ValueError("source must be pubchem or pool")
    k = (500 if source == "pubchem" else 2000) if k is None else k
    workers = (os.cpu_count() or 1) if workers is None else workers
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    if isinstance(holdout_sample, bool) or not isinstance(holdout_sample, int) or holdout_sample < 0:
        raise ValueError("holdout_sample must be a nonnegative integer")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if not isfinite(tolerance_ppm) or tolerance_ppm <= 0:
        raise ValueError("tolerance_ppm must be finite and positive")
    output = output or Path(f"data/stage_d/reranking_{source}.json")
    _under_data(output)
    _under_data(cache_dir)
    manifest = json.loads(manifest_path.read_text())
    check_manifest(manifest)
    parquet = pq.ParquetFile(train)
    info = manifest["input"]
    if (info["filename"], info["rows"], info["row_groups"]) != (
        train.name, parquet.metadata.num_rows, parquet.num_row_groups,
    ):
        raise ValueError("Manifest does not match the training parquet layout")
    chosen = _panel_entries(manifest, holdout_sample)
    queries: dict[int, dict] = {}
    for row, values in selected_rows(parquet, set(chosen), COLUMNS):
        source_label, supplied, adduct, precursor, mzs, intensities, answer = values
        panel, expected, aliases = chosen[row]
        if source_label != expected["source"] or supplied != expected["inchikey14"]:
            raise ValueError(f"Manifest row {row} source or identity differs from parquet")
        queries[row] = {
            "panel": panel, "source": source_label, "aliases": aliases,
            "adduct": adduct, "precursor_mz": precursor, "mzs": mzs,
            "intensities": intensities, "answer": answer,
        }
    candidates, full_ranks, unsupported, cache_hit = _load_or_build_candidates(
        source, queries, parquet, manifest, catalog, smiles, pool, cache_dir, k,
        holdout_sample, tolerance_ppm,
    )

    scoring_started = perf_counter()
    score_rows = [row for row in queries if candidates[row]]
    score_function = scorer or fragmentation_scorer
    jobs = [(
        score_function, [smiles_value for smiles_value, _ in candidates[row]],
        queries[row]["precursor_mz"], queries[row]["mzs"], queries[row]["intensities"],
        queries[row]["adduct"],
    ) for row in score_rows]
    if workers == 1:
        scores = [_score_job(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            scores = list(executor.map(_score_job, jobs, chunksize=max(1, len(jobs) // (workers * 4))))
    scoring_seconds = perf_counter() - scoring_started
    # Per-candidate scores for later channel fusion (same row/1-based position keys as the candidate cache).
    scores_output = scores_output or output.with_name(f"frag_scores_{source}.parquet")
    _under_data(scores_output)
    scores_output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        "panel": [queries[row]["panel"] for row, values in zip(score_rows, scores) for _ in values],
        "query_row": [row for row, values in zip(score_rows, scores) for _ in values],
        "position": [position for values in scores for position in range(1, len(values) + 1)],
        "frag_score": [float(value) for values in scores for value in values],
    }), scores_output)

    predictions: dict[str, dict[str, list[str]]] = {"first_stage": {}, "fragmentation": {}}
    solutions = {str(row): query["answer"] for row, query in queries.items()}
    for row, values in zip(score_rows, scores):
        items = candidates[row]
        if len(values) != len(items):
            raise ValueError(f"Scorer returned {len(values)} scores for {len(items)} candidates")
        if any(not isfinite(value) for value in values):
            raise ValueError("Scorer returned a nonfinite score")
        first = _prediction(items, list(range(len(items))))
        reranked = _prediction(items, sorted(range(len(items)), key=lambda i: (-values[i], i)))
        if first:
            predictions["first_stage"][str(row)] = first
        if reranked:
            predictions["fragmentation"][str(row)] = reranked
    reciprocal: dict[str, dict[str, float]] = {}
    for ranking in ("first_stage", "fragmentation"):
        reciprocal[ranking] = (
            evaluate(solutions, predictions[ranking]).reciprocal_ranks
            if solutions and predictions[ranking] else {row: 0.0 for row in solutions}
        )

    panels = {
        "np": [row for row in queries if queries[row]["panel"] == "np"],
        "holdout": [row for row in queries if queries[row]["panel"] == "holdout"],
        "holdout_gnps": [row for row in queries if queries[row]["panel"] == "holdout" and queries[row]["source"] == "gnps"],
        "holdout_riken": [row for row in queries if queries[row]["panel"] == "holdout" and queries[row]["source"] == "riken"],
    }
    results: dict[str, dict] = {}
    for panel, rows in panels.items():
        ids = [str(row) for row in rows]
        # Candidate keys (standard key14 for PubChem, official key for the pool) are
        # matched against the query's aliases; canonicalising every candidate here
        # would dominate the run time on PubChem windows.
        reachable = [row for row in rows if any(key in queries[row]["aliases"] for _, key in candidates[row])]
        reachable_ids = [str(row) for row in reachable]
        count = len(rows)
        sizes = [len(candidates[row]) for row in rows]
        results[panel] = {
            **{ranking: _metrics(ids, reciprocal[ranking]) for ranking in reciprocal},
            "queries_without_candidates": sum(size == 0 for size in sizes),
            "answer_in_candidates": {
                "count": len(reachable), "fraction": len(reachable) / count if count else 0.0,
            },
            "conditional": {
                ranking: {
                    "top1": _metrics(reachable_ids, reciprocal[ranking])["top1"],
                    "mrr_at_25": _metrics(reachable_ids, reciprocal[ranking])["mrr_at_25"],
                } for ranking in reciprocal
            },
            "first_stage_recall_curve": {
                **{str(point): sum(_within_rank(full_ranks[row], point) for row in rows) / count if count else 0.0
                   for point in CURVE_POINTS},
                "all": sum(full_ranks[row] is not None for row in rows) / count if count else 0.0,
            },
            "candidates_per_query": {
                "median": float(np.median(sizes)) if sizes else 0.0,
                "p90": float(np.percentile(sizes, 90)) if sizes else 0.0,
            },
        }
    total_candidates = sum(map(len, candidates.values()))
    summary = {
        "source": source,
        "parameters": {"k": k, "holdout_sample": holdout_sample, "workers": workers,
                       "tolerance_ppm": tolerance_ppm, "manifest_seed": manifest["seed"]},
        "results": results,
        "candidate_totals": {"queries": len(queries), "candidates": total_candidates,
                             "queries_without_neutral_mass": unsupported},
        "cache_hit": cache_hit,
        "scoring_wall_seconds": round(scoring_seconds, 3),
        "scoring_mean_ms_per_candidate": round(scoring_seconds * 1000 / total_candidates, 3) if total_candidates else 0.0,
        "runtime_seconds": round(perf_counter() - started, 3),
        "scope": SCOPE,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("pubchem", "pool"), required=True)
    parser.add_argument("--k", type=int)
    parser.add_argument("--holdout-sample", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/analysis/validation.json"))
    parser.add_argument("--catalog", type=Path, default=Path("data/catalog/pubchem-2026-09-27"))
    parser.add_argument("--smiles", type=Path, default=Path("data/external/pubchem-2026-09-27/CID-SMILES.gz"))
    parser.add_argument("--pool", type=Path, default=Path("data/pool/train-coconut-2026-09/pool.parquet"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/stage_d/cache"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tolerance-ppm", type=float, default=10.0)
    args = parser.parse_args()
    print(json.dumps(run(
        train=args.train, manifest_path=args.manifest, catalog=args.catalog,
        smiles=args.smiles, pool=args.pool, cache_dir=args.cache_dir, output=args.output,
        source=args.source, k=args.k, holdout_sample=args.holdout_sample,
        workers=args.workers, tolerance_ppm=args.tolerance_ppm,
    ), sort_keys=True))


if __name__ == "__main__":
    main()
