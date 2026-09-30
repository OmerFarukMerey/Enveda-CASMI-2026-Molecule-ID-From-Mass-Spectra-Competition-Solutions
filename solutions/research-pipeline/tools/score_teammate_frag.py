"""Score a reranking candidate cache with fusion-v4n's MetFrag-parsimony re-scorer and write a fusion channel.

The re-scorer (`solutions/fusion-v4n/nb/embed/frag_rescore.py` on the teammate branch) is loaded read-only from
`--module`. Each proxy query (manifest row, spectrum from train.parquet, the same row selection as
tools/evaluate_reranking.py) becomes one single-spectrum `spectra` list; the mode is the adduct's charge sign.
`--cfg ours` runs our `fragmentation_scorer` through the same harness, for timing under identical conditions.

Output: a parquet with (panel, query_row, position, frag_score) on the cache's 1-based positions, readable by
tools/evaluate_fusion.py unchanged (None/unparseable -> -1), and a JSON summary next to it with the timing.
numba makes the teammate enumeration ~100x faster; it is not a project dependency, so run with
`uv run --with numba python tools/score_teammate_frag.py ...`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
from types import ModuleType

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.paths import DATA, RAW
from tools.build_validation import check_manifest
from tools.evaluate_reranking import COLUMNS, _panel_entries, _under_data, fragmentation_scorer
from src.fragmentation import polarity_of
from src.library_search import selected_rows

CONFIGS = ("default", "baseline", "ours")
Job = tuple[int, list[str], float, list[float], list[float], str | None]

_MODULE: ModuleType | None = None
_CACHE: dict = {}


def load_module(path: Path) -> ModuleType:
    """Import a module from a file; it is registered under its stem because numba's on-disk cache re-imports it."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def _init_worker(module_path: str | None) -> None:
    global _MODULE
    if module_path is not None:
        _MODULE = load_module(Path(module_path))
        _MODULE.warmup()


def teammate_scores(module: ModuleType, cfg: dict, job: Job, cache: dict) -> list[float]:
    """One single-spectrum molecule through `score_molecule`; None (unparseable SMILES) -> -1."""
    _, smiles, precursor, mzs, intensities, adduct = job
    it = np.asarray(intensities, dtype=np.float64)
    peak = float(np.nanmax(it)) if it.size else 0.0
    spectra = [{
        "mz": np.asarray(mzs, dtype=np.float64), "it": it / peak if peak > 0 else it,
        "adduct": adduct, "prec": float(precursor), "mode": polarity_of(adduct),
    }]
    scores = module.score_molecule(spectra, smiles, cfg, cache)
    return [-1.0 if value is None else float(value) for value in scores]


def _score(args: tuple[str, Job]) -> tuple[int, list[float], float]:
    config, job = args
    started = perf_counter()
    if config == "ours":
        scores = fragmentation_scorer(job[1], job[2], job[3], job[4], job[5])
    else:
        assert _MODULE is not None
        cfg = _MODULE.DEFAULT_CFG if config == "default" else _MODULE.BASELINE_CFG
        scores = teammate_scores(_MODULE, cfg, job, _CACHE)
    return job[0], scores, perf_counter() - started


def _jobs(candidates: Path, train: Path, manifest_path: Path, holdout_sample: int,
          limit: int | None) -> tuple[list[Job], dict[int, str]]:
    table = pq.read_table(candidates, columns=["panel", "query_row", "position", "smiles"]).to_pydict()
    by_row: dict[int, dict[int, str]] = {}
    panels: dict[int, str] = {}
    for panel, row, position, smiles in zip(table["panel"], table["query_row"], table["position"], table["smiles"]):
        by_row.setdefault(row, {})[position] = smiles
        panels[row] = panel
    rows = sorted(by_row)
    if limit is not None:
        rows = rows[:: max(1, len(rows) // limit)][:limit]
    manifest = json.loads(manifest_path.read_text())
    check_manifest(manifest)
    entries = _panel_entries(manifest, holdout_sample)
    missing = [row for row in rows if row not in entries or entries[row][0] != panels[row]]
    if missing:
        raise ValueError(f"{len(missing)} cache rows are not in the manifest selection, e.g. {missing[:3]}")
    spectra: dict[int, tuple[float, list[float], list[float], str | None]] = {}
    for row, values in selected_rows(pq.ParquetFile(train), set(rows), COLUMNS):
        source, key, adduct, precursor, mzs, intensities, _ = values
        expected = entries[row][1]
        if source != expected["source"] or key != expected["inchikey14"]:
            raise ValueError(f"Manifest row {row} source or identity differs from parquet")
        spectra[row] = (precursor, mzs, intensities, adduct)
    jobs: list[Job] = []
    for row in rows:
        positions = by_row[row]
        if sorted(positions) != list(range(1, len(positions) + 1)):
            raise ValueError(f"Candidate positions for row {row} are not 1..{len(positions)}")
        precursor, mzs, intensities, adduct = spectra[row]
        jobs.append((row, [positions[p] or "" for p in range(1, len(positions) + 1)], precursor, mzs, intensities, adduct))
    return jobs, panels


def run(candidates: Path, output: Path, config: str = "default",
        module: Path = DATA / "stage_d/ext/frag_rescore.py", train: Path = RAW / "train.parquet",
        manifest_path: Path = DATA / "analysis/validation.json", holdout_sample: int = 1000,
        workers: int = 4, limit: int | None = None) -> dict:
    if config not in CONFIGS:
        raise ValueError(f"config must be one of {CONFIGS}")
    if workers < 1:
        raise ValueError("workers must be a positive integer")
    _under_data(output)
    started = perf_counter()
    jobs, panels = _jobs(candidates, train, manifest_path, holdout_sample, limit)
    module_path = None if config == "ours" else str(module)
    numba = None
    if module_path is not None:
        numba = bool(load_module(module).HAVE_NUMBA)
    # Largest queries first so the pool's tail is short.
    ordered = sorted(jobs, key=lambda job: -len(job[1]))
    scoring_started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(module_path,)) as executor:
        results = list(executor.map(_score, [(config, job) for job in ordered], chunksize=4))
    scoring_seconds = perf_counter() - scoring_started
    by_row = {row: (scores, seconds) for row, scores, seconds in results}
    records: dict[str, list] = {"panel": [], "query_row": [], "position": [], "frag_score": []}
    for row, smiles, *_ in jobs:
        scores, _ = by_row[row]
        if len(scores) != len(smiles) or not all(np.isfinite(scores)):
            raise ValueError(f"Row {row}: bad scores")
        records["panel"].extend([panels[row]] * len(scores))
        records["query_row"].extend([row] * len(scores))
        records["position"].extend(range(1, len(scores) + 1))
        records["frag_score"].extend(scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        "panel": pa.array(records["panel"], type=pa.string()),
        "query_row": pa.array(records["query_row"], type=pa.int64()),
        "position": pa.array(records["position"], type=pa.int32()),
        "frag_score": pa.array(records["frag_score"], type=pa.float64()),
    }), output)
    count = len(records["frag_score"])
    busy = sum(seconds for _, seconds in by_row.values())
    summary = {
        "candidates_file": str(candidates), "config": config, "output": str(output),
        "module": None if module_path is None else str(module),
        "module_sha256": None if module_path is None else hashlib.sha256(module.read_bytes()).hexdigest(),
        "numba": numba, "workers": workers, "queries": len(jobs), "candidates": count,
        "unparseable": int(sum(value < 0 for value in records["frag_score"])),
        "scoring_wall_seconds": round(scoring_seconds, 2),
        "scoring_worker_seconds": round(busy, 2),
        "worker_ms_per_candidate": round(1000 * busy / count, 4) if count else 0.0,
        "wall_candidates_per_second": round(count / scoring_seconds, 1) if scoring_seconds else 0.0,
        "runtime_seconds": round(perf_counter() - started, 2),
    }
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True, help="reranking candidate cache parquet")
    parser.add_argument("--output", type=Path, required=True, help="channel parquet under data/")
    parser.add_argument("--cfg", choices=CONFIGS, default="default",
                        help="teammate DEFAULT_CFG, BASELINE_CFG, or our fragmentation_scorer")
    parser.add_argument("--module", type=Path, default=DATA / "stage_d/ext/frag_rescore.py")
    parser.add_argument("--train", type=Path, default=RAW / "train.parquet")
    parser.add_argument("--manifest", type=Path, default=DATA / "analysis/validation.json")
    parser.add_argument("--holdout-sample", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="score an evenly spaced subset of N queries (timing)")
    args = parser.parse_args()
    print(json.dumps(run(
        args.candidates, args.output, args.cfg, args.module, args.train, args.manifest,
        args.holdout_sample, args.workers, args.limit,
    ), sort_keys=True))


if __name__ == "__main__":
    main()
