"""Evaluate mass-shift-aware analog propagation on cached validation candidates."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_validation import check_manifest, class1_library_filter
from src.analogs import AnalogIndex
from src.library_search import selected_rows
from src.metric import canonicalize_smiles_to_ik14, evaluate


_QUERY_COLUMNS = ["ingest_lib", "inchikey14", "adduct", "precursor_mz", "ms2_mzs",
                  "ms2_normalized_intensities", "normalized_smiles"]
_CANDIDATE_COLUMNS = ["panel", "query_row", "position", "smiles", "key"]
_INDEX: AnalogIndex | None = None


def _under_data(path: Path) -> None:
    if not path.resolve().is_relative_to(Path("data").resolve()):
        raise ValueError("Evaluation outputs and caches must be under data/")


def _initialize_worker(directory: Path) -> None:
    global _INDEX
    _INDEX = AnalogIndex.load(directory)


def _score_job(
    job: tuple[int, str | None, float, list[float], list[float], frozenset[str], list[str]],
) -> tuple[int, list[float], float]:
    if _INDEX is None:
        raise RuntimeError("Analog index was not loaded in the worker")
    row, adduct, precursor, mzs, intensities, aliases, smiles = job
    analogs = _INDEX.analogs(precursor, adduct, mzs, intensities, aliases)
    return row, _INDEX.score_candidates(analogs, smiles), analogs[0][1] if analogs else 0.0


def _prediction(items: list[dict], order: list[int]) -> list[str]:
    seen: set[str] = set()
    guesses: list[str] = []
    for index in order:
        smiles = items[index]["smiles"]
        key = canonicalize_smiles_to_ik14(smiles)
        if key is None or key in seen:
            continue
        seen.add(key)
        guesses.append(smiles)
        if len(guesses) == 25:
            break
    return guesses


def _metric(ids: list[str], ranks: dict[str, float]) -> dict[str, float | int]:
    count = len(ids)
    return {
        "count": count,
        "recall_at_25": sum(ranks[item] > 0 for item in ids) / count if count else 0.0,
        "top1": sum(ranks[item] == 1.0 for item in ids) / count if count else 0.0,
        "mrr_at_25": sum(ranks[item] for item in ids) / count if count else 0.0,
    }


def _index_summary(directory: Path, index: AnalogIndex) -> dict:
    return {
        "build_seconds": round(index.build_seconds, 3),
        "representatives_by_polarity": {
            polarity: int((index.polarities == polarity).sum()) for polarity in ("+", "-")
        },
        "index_bytes": sum(path.stat().st_size for path in directory.rglob("*") if path.is_file()),
    }


def run(
    candidates: Path | None = None,
    train: Path = Path("data/raw/train.parquet"),
    manifest_path: Path = Path("data/analysis/validation.json"),
    index_dir: Path = Path("data/stage_d/analog_index"),
    output: Path = Path("data/stage_d/analog_evaluation.json"),
    scores_path: Path = Path("data/stage_d/analog_scores.parquet"),
    build_only: bool = False,
    workers: int | None = None,
) -> dict:
    started = perf_counter()
    for path in (index_dir, output, scores_path):
        _under_data(path)
    if candidates is not None:
        _under_data(candidates)
    if not build_only and candidates is None:
        raise ValueError("--candidates is required unless --build-only is set")
    worker_count = min(4, os.cpu_count() or 1) if workers is None else workers
    if isinstance(worker_count, bool) or worker_count < 1:
        raise ValueError("workers must be positive")

    manifest = json.loads(manifest_path.read_text())
    check_manifest(manifest)
    parquet = pq.ParquetFile(train)
    info = manifest["input"]
    if (info["filename"], info["rows"], info["row_groups"]) != (
        train.name, parquet.metadata.num_rows, parquet.num_row_groups,
    ):
        raise ValueError("Manifest does not match the training parquet layout")
    if (index_dir / "metadata.json").exists():
        index = AnalogIndex.load(index_dir)
        index_cached = True
    else:
        index = AnalogIndex.build(train, class1_library_filter(manifest), workers=worker_count)
        index.save(index_dir)
        index_cached = False
    index_info = _index_summary(index_dir, index)
    if build_only:
        summary = {"index": index_info, "index_cached": index_cached,
                   "runtime_seconds": round(perf_counter() - started, 3)}
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
        return summary
    assert candidates is not None

    candidate_table = pq.read_table(candidates, columns=_CANDIDATE_COLUMNS)
    grouped: dict[int, list[dict]] = defaultdict(list)
    for item in candidate_table.to_pylist():
        row = item["query_row"]
        if not isinstance(row, int) or not isinstance(item["position"], int):
            raise ValueError("Candidate query_row and position must be integers")
        grouped[row].append(item)
    for items in grouped.values():
        items.sort(key=lambda item: item["position"])
        if len({item["position"] for item in items}) != len(items):
            raise ValueError("Duplicate candidate positions for a query")
    entries = {
        **{entry["query"]["row_index"]: ("np", entry) for entry in manifest["class1_single_spectrum"]},
        **{entry["query"]["row_index"]: ("holdout", entry) for entry in manifest["structure_holdout"]},
    }
    if set(grouped) - set(entries):
        raise ValueError("Candidate file contains query rows absent from the manifest")
    queries: dict[int, dict] = {}
    for row, values in selected_rows(parquet, set(grouped), _QUERY_COLUMNS):
        source, key, adduct, precursor, mzs, intensities, answer = values
        panel, entry = entries[row]
        expected = entry["query"]
        if source != expected["source"] or key != expected["inchikey14"]:
            raise ValueError(f"Manifest row {row} source or identity differs from parquet")
        if any(item["panel"] != panel for item in grouped[row]):
            raise ValueError(f"Candidate panel differs from manifest for row {row}")
        queries[row] = {"panel": panel, "source": source, "adduct": adduct,
                        "precursor": precursor, "mzs": mzs, "intensities": intensities,
                        "answer": answer, "aliases": frozenset(entry["identity_aliases"])}

    # Workers each load the saved index once. The parent index is discarded before
    # creating them so spawned processes do not inherit an extra copy.
    del index
    jobs = [(row, query["adduct"], query["precursor"], query["mzs"],
             query["intensities"], query["aliases"],
             [item["smiles"] for item in grouped[row]]) for row, query in queries.items()]
    scoring_started = perf_counter()
    if worker_count == 1:
        _initialize_worker(index_dir)
        scored = map(_score_job, jobs)
        results = list(scored)
    else:
        with ProcessPoolExecutor(max_workers=worker_count, initializer=_initialize_worker,
                                 initargs=(index_dir,)) as executor:
            results = list(executor.map(_score_job, jobs, chunksize=1))
    scoring_seconds = perf_counter() - scoring_started
    score_map = {row: (values, best) for row, values, best in results}

    predictions: dict[str, dict[str, list[str]]] = {"first_stage": {}, "analog": {}}
    solutions = {str(row): query["answer"] for row, query in queries.items()}
    records: dict[str, list] = {"panel": [], "query_row": [], "position": [], "analog_score": []}
    reachable: dict[int, bool] = {}
    for row, items in grouped.items():
        scores, _ = score_map[row]
        if len(scores) != len(items):
            raise ValueError("Analog scoring returned the wrong number of candidates")
        candidate_keys = [canonicalize_smiles_to_ik14(item["smiles"]) for item in items]
        answer_keys = {key for token in queries[row]["answer"].split(",")
                       if (key := canonicalize_smiles_to_ik14(token)) is not None}
        reachable[row] = any(key in answer_keys for key in candidate_keys if key is not None)
        first = _prediction(items, list(range(len(items))))
        analog = _prediction(items, sorted(range(len(items)),
                                            key=lambda i: (-scores[i], items[i]["position"])))
        if first:
            predictions["first_stage"][str(row)] = first
        if analog:
            predictions["analog"][str(row)] = analog
        for item, score in zip(items, scores):
            records["panel"].append(item["panel"])
            records["query_row"].append(row)
            records["position"].append(item["position"])
            records["analog_score"].append(score)

    reciprocal = {
        name: (evaluate(solutions, guesses).reciprocal_ranks if guesses else
               {query_id: 0.0 for query_id in solutions})
        for name, guesses in predictions.items()
    }
    panels = {
        "np": [row for row in queries if queries[row]["panel"] == "np"],
        "holdout": [row for row in queries if queries[row]["panel"] == "holdout"],
        "holdout_gnps": [row for row in queries if queries[row]["panel"] == "holdout"
                         and queries[row]["source"] == "gnps"],
        "holdout_riken": [row for row in queries if queries[row]["panel"] == "holdout"
                          and queries[row]["source"] == "riken"],
    }
    panel_results: dict[str, dict] = {}
    for panel, rows in panels.items():
        ids = [str(row) for row in rows]
        found = [str(row) for row in rows if reachable[row]]
        panel_results[panel] = {
            **{name: _metric(ids, ranks) for name, ranks in reciprocal.items()},
            "answer_in_candidates": len(found),
            "conditional_mrr_at_25": {
                name: _metric(found, ranks)["mrr_at_25"] for name, ranks in reciprocal.items()
            },
            "mean_best_analog_similarity": (
                sum(score_map[row][1] for row in rows) / len(rows) if rows else 0.0
            ),
        }
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        "panel": pa.array(records["panel"], type=pa.string()),
        "query_row": pa.array(records["query_row"], type=pa.int64()),
        "position": pa.array(records["position"], type=pa.int32()),
        "analog_score": pa.array(records["analog_score"], type=pa.float64()),
    }), scores_path)
    summary = {"results": panel_results, "index": index_info, "index_cached": index_cached,
               "queries": len(queries), "candidates": candidate_table.num_rows,
               "workers": worker_count, "scoring_seconds": round(scoring_seconds, 3),
               "runtime_seconds": round(perf_counter() - started, 3),
               "scope": "One-spectrum validation proxies; not a hidden-test estimate."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path("data/analysis/validation.json"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/stage_d/analog_index"))
    parser.add_argument("--output", type=Path, default=Path("data/stage_d/analog_evaluation.json"))
    parser.add_argument("--scores", type=Path, default=Path("data/stage_d/analog_scores.parquet"))
    parser.add_argument("--workers", type=int)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.candidates, args.train, args.manifest, args.index_dir,
                         args.output, args.scores, args.build_only, args.workers), sort_keys=True))


if __name__ == "__main__":
    main()
