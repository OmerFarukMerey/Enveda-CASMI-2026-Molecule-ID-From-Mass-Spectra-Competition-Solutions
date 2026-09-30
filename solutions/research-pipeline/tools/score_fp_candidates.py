"""Fingerprint-model scores (f·z) for a reranking candidate cache, for tools/evaluate_fusion.py.

For each query row in the cache, the FPNet logits of its spectrum are scored against the fingerprint of every
candidate SMILES (src/fingerprints.py). Unparseable candidates get fp_score 0 (they are ranked last by the
fragmentation channel anyway). Output: parquet (query_row, position, fp_score) under data/.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.paths import DATA, RAW
from src.fingerprints import FP_BYTES, fingerprint_bits, pack
from src.fpnet import FPNetPredictor, fp_scores
from src.library_search import selected_rows

COLUMNS = ["adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]


@lru_cache(maxsize=500_000)
def _packed(smiles: str) -> bytes:
    bits = fingerprint_bits(smiles)
    return (pack(bits) if bits is not None else np.zeros(FP_BYTES, np.uint8)).tobytes()


def run(candidates: Path, train: Path, fpnet: Path, output: Path) -> dict:
    started = perf_counter()
    if "data" not in output.resolve().parts:
        raise ValueError("Output must be placed under data/")
    table = pq.read_table(candidates, columns=["query_row", "position", "smiles"]).to_pydict()
    by_row: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for row, position, smiles in zip(table["query_row"], table["position"], table["smiles"]):
        by_row[int(row)].append((int(position), smiles or ""))
    spectra = dict(selected_rows(pq.ParquetFile(train), set(by_row), COLUMNS))
    rows = sorted(by_row)
    logits = FPNetPredictor.load(fpnet).logits(
        [(spectra[r][1], spectra[r][0], spectra[r][2], spectra[r][3]) for r in rows])
    records: dict[str, list] = {"query_row": [], "position": [], "fp_score": []}
    for row, z in zip(rows, logits):
        items = sorted(by_row[row])
        packed = np.frombuffer(b"".join(_packed(smiles) for _, smiles in items), dtype=np.uint8).reshape(-1, FP_BYTES)
        scores = fp_scores(z, packed) if z.any() else np.zeros(len(items), np.float32)
        records["query_row"].extend([row] * len(items))
        records["position"].extend(position for position, _ in items)
        records["fp_score"].extend(float(value) for value in scores)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(records), output)
    return {"queries": len(rows), "candidates": len(records["fp_score"]),
            "seconds": round(perf_counter() - started, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--train", type=Path, default=RAW / "train.parquet")
    parser.add_argument("--fpnet", type=Path, default=DATA / "fpnet/proxy")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.candidates, args.train, args.fpnet, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
