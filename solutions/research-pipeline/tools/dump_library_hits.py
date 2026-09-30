"""Record library-search hits for the proxy queries in a reranking candidate cache.

Runs the submission pipeline's library channel (`src.pipeline.library_candidates`, same settings) on each query
row of the cache, with `class1_library_filter(manifest)` as the eligibility rule, and writes one row per
(query_row, official key) with the best cosine and its SMILES. Keys are official keys via the pool mapping, so
they are comparable with pool candidate keys. Output (under data/) feeds tools/evaluate_fusion.py.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.paths import DATA, RAW
from tools.build_validation import check_manifest, class1_library_filter
from src.library_search import selected_rows
from src.pipeline import QuerySpectrum, Settings, library_candidates
from src.pool import load_pool

COLUMNS = ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]


def run(candidates: Path, train: Path, manifest_path: Path, pool_path: Path, output: Path) -> dict:
    if "data" not in output.resolve().parts:
        raise ValueError("Output must be placed under data/")
    manifest = json.loads(manifest_path.read_text())
    check_manifest(manifest)
    rows = sorted({int(value) for value in pq.read_table(candidates, columns=["query_row"]).column(0).to_pylist()
                   if value is not None})
    parquet = pq.ParquetFile(train)
    queries = [
        QuerySpectrum(str(row), adduct, mz, mzs, intensities)
        for row, (adduct, mz, mzs, intensities) in selected_rows(parquet, set(rows), COLUMNS)
    ]
    hits = library_candidates(queries, parquet, class1_library_filter(manifest), Settings(), Counter())
    canonical_of = load_pool(pool_path).canonical_of_key()
    records: dict[str, list] = {"query_row": [], "key": [], "cosine": [], "smiles": []}
    for molecule, by_key in hits.items():
        best: dict[str, tuple[float, str]] = {}
        for supplied, (cosine, _ppm, _row, smiles) in by_key.items():
            key = canonical_of.get(supplied, supplied)
            if key not in best or cosine > best[key][0]:
                best[key] = (cosine, smiles)
        for key, (cosine, smiles) in best.items():
            records["query_row"].append(int(molecule))
            records["key"].append(key)
            records["cosine"].append(float(cosine))
            records["smiles"].append(smiles)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(records), output)
    return {"queries": len(queries), "queries_with_hits": len(hits), "hits": len(records["key"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=RAW / "train.parquet")
    parser.add_argument("--manifest", type=Path, default=DATA / "analysis/validation.json")
    parser.add_argument("--pool", type=Path, default=DATA / "pool/train-coconut-2026-09/pool.parquet")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.candidates, args.train, args.manifest, args.pool, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
