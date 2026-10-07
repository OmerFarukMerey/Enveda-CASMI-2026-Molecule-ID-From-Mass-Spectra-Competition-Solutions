"""Cross-instrument proxy: timsTOF queries whose structure is in the library only via other sources.

Queries are enveda-180 (timsTOF) spectra whose structure also has spectra in a non-Enveda source, excluding
Stage A class-1 and structure-holdout groups. For every panel structure, all Enveda rows of all its aliases
(training keys sharing its official key, via the pool) are removed from the library; its other-source rows stay.
Everything else follows `class1_library_filter`. One query spectrum per structure, chosen deterministically.

The same submission pipeline is scored with and without Stage D reranking (official metric). Results are split
by whether the answer has a library hit with cosine >= min_library_cosine under the exact-adduct gate, the case
the library channel already handles. Output holds aggregates only and belongs under ignored data/.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Callable

import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.paths import DATA, RAW
from tools.build_validation import check_manifest, class1_library_filter
from src.analogs import AnalogIndex
from src.library_search import METADATA_COLUMNS, selected_rows
from src.metric import evaluate
from src.pipeline import QuerySpectrum, Settings, library_candidates, predict
from src.pool import load_pool

QUERY_SOURCE = "enveda-180"
ENVEDA_SOURCES = frozenset({"enveda-180", "enveda-np-examples"})
COLUMNS = ["ingest_lib", "inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
           "normalized_smiles"]


def xinst_filter(manifest: dict, panel_aliases: frozenset[str]) -> Callable[[int, str | None, str | None], bool]:
    """class1_library_filter, plus: no Enveda row of any panel structure alias."""
    base = class1_library_filter(manifest)

    def allowed(row: int, supplied: str | None, source: str | None) -> bool:
        if supplied in panel_aliases and source in ENVEDA_SOURCES:
            return False
        return base(row, supplied, source)

    return allowed


def select_panel(train: Path, manifest: dict, pool_path: Path, seed: int) -> tuple[dict[int, frozenset[str]], frozenset[str]]:
    """query row -> aliases of its structure, and the union of panel aliases."""
    excluded = set(manifest["excluded_invalid_identity_aliases"])
    for entry in manifest["structure_holdout"] + manifest["class1_single_spectrum"]:
        excluded.update(entry["identity_aliases"])
    pool = load_pool(pool_path)
    canonical_of = pool.canonical_of_key()
    aliases_of: dict[str, set[str]] = defaultdict(set)
    for key, canonical in canonical_of.items():
        aliases_of[canonical].add(key)

    query_rows: dict[str, list[int]] = defaultdict(list)   # canonical -> enveda-180 rows
    other_source: set[str] = set()                           # canonical keys with a non-Enveda row
    offset = 0
    parquet = pq.ParquetFile(train)
    for batch in parquet.iter_batches(columns=METADATA_COLUMNS[:2], batch_size=65536, use_threads=False):
        for local, (source, key) in enumerate(zip(batch.column(0).to_pylist(), batch.column(1).to_pylist())):
            if not key or key not in canonical_of:
                continue
            canonical = canonical_of[key]
            if source == QUERY_SOURCE:
                query_rows[canonical].append(offset + local)
            elif source not in ENVEDA_SOURCES:
                other_source.add(canonical)
        offset += batch.num_rows

    panel: dict[int, frozenset[str]] = {}
    for canonical, rows in query_rows.items():
        aliases = frozenset(aliases_of[canonical] | {canonical})
        if canonical not in other_source or aliases & excluded:
            continue
        row = min(rows, key=lambda r: hashlib.sha256(f"{seed}:{r}".encode()).digest())
        panel[row] = aliases
    union = frozenset(alias for aliases in panel.values() for alias in aliases)
    return panel, union


def _metrics(ids: list[str], ranks: dict[str, float]) -> dict[str, float | int]:
    count = len(ids)
    return {
        "count": count,
        "candidate_recall_at_25": sum(ranks[i] > 0 for i in ids) / count if count else 0.0,
        "top1": sum(ranks[i] == 1.0 for i in ids) / count if count else 0.0,
        "mrr_at_25": sum(ranks[i] for i in ids) / count if count else 0.0,
    }


def run(train: Path, manifest_path: Path, pool_path: Path, index_dir: Path, output: Path, workers: int,
        fpnet: Path | None = None, w_fp: float = 0.0, configs: tuple[str, ...] = ("first_stage", "stage_d"),
        w_prior: float | None = None) -> dict:
    started = perf_counter()
    for path in (index_dir, output):
        if "data" not in path.resolve().parts:
            raise ValueError("Private evaluation files must be placed under data/")
    manifest = json.loads(manifest_path.read_text())
    check_manifest(manifest)
    panel, union = select_panel(train, manifest, pool_path, manifest["seed"])
    allowed = xinst_filter(manifest, union)

    parquet = pq.ParquetFile(train)
    queries: list[QuerySpectrum] = []
    solutions: dict[str, str] = {}
    adducts: Counter[str] = Counter()
    for row, (source, supplied, adduct, mz, mzs, intensities, answer) in selected_rows(parquet, set(panel), COLUMNS):
        if source != QUERY_SOURCE or supplied not in panel[row]:
            raise ValueError(f"Panel row {row} source or identity changed")
        queries.append(QuerySpectrum(str(row), adduct, mz, mzs, intensities))
        solutions[str(row)] = answer
        adducts[str(adduct)] += 1

    if not (index_dir / "metadata.json").exists():
        AnalogIndex.build(train, allowed, workers=workers).save(index_dir)

    # Which answers the library channel already catches (exact adduct, cosine >= threshold).
    settings = Settings()
    hits = library_candidates(queries, parquet, allowed, settings, Counter())
    strong = {q.molecule_id for q in queries
              if any(cosine >= settings.min_library_cosine
                     for key, (cosine, *_rest) in hits.get(q.molecule_id, {}).items() if key in panel[int(q.molecule_id)])}
    subsets = {
        "all": list(solutions),
        "answer_strong_library_hit": [m for m in solutions if m in strong],
        "answer_no_strong_library_hit": [m for m in solutions if m not in strong],
    }
    results: dict[str, dict] = {}
    variants = {"first_stage": replace(settings, rerank=False), "stage_d": settings,
                "stage_d_fp": replace(settings, w_fp=w_fp,
                                      w_prior=settings.w_prior if w_prior is None else w_prior)}
    for name in configs:
        predictions, _ = predict(queries, train, pool_path, allowed=allowed, analog_index=index_dir,
                                 fpnet=fpnet, settings=variants[name])
        ranks = evaluate(solutions, predictions).reciprocal_ranks
        results[name] = {subset: _metrics(ids, ranks) for subset, ids in subsets.items()}
    summary = {
        "panel": {"queries": len(queries), "aliases": len(union), "query_source": QUERY_SOURCE,
                  "top_adducts": dict(adducts.most_common(6))},
        "results": results,
        "library_rule": "class1_library_filter minus Enveda rows of panel aliases",
        "runtime_seconds": round(perf_counter() - started, 1),
        "scope": "Cross-instrument proxy (synthetic enveda-180 chemistry); not a hidden-test estimate.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, default=RAW / "train.parquet")
    parser.add_argument("--manifest", type=Path, default=DATA / "analysis/validation.json")
    parser.add_argument("--pool", type=Path, default=DATA / "pool/train-coconut-2026-09/pool.parquet")
    parser.add_argument("--index-dir", type=Path, default=DATA / "stage_d/analog_index_xinst")
    parser.add_argument("--output", type=Path, default=DATA / "analysis/xinst_proxy.json")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fpnet", type=Path, default=None, help="FPNet trained with rule proxy")
    parser.add_argument("--w-fp", type=float, default=0.0)
    parser.add_argument("--w-prior", type=float, default=None, help="w_prior for stage_d_fp (default: Settings)")
    parser.add_argument("--configs", default="first_stage,stage_d", help="comma list of first_stage,stage_d,stage_d_fp")
    args = parser.parse_args()
    print(json.dumps(run(args.train, args.manifest, args.pool, args.index_dir, args.output, args.workers,
                         args.fpnet, args.w_fp, tuple(args.configs.split(",")), args.w_prior), sort_keys=True))


if __name__ == "__main__":
    main()
