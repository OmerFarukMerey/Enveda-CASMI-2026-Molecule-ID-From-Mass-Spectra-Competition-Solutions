"""Packed fingerprints (src/fingerprints.py) for every pool row, aligned with pool.parquet order.

Writes `fingerprints.npy` (rows × FP_BYTES uint8) next to the pool; unparseable SMILES get all-zero rows and are
counted. RDKit runs locally so inference only unpacks bits.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.paths import DATA
from src.fingerprints import FP_BYTES

CHUNK = 5000


def _chunk(smiles: list[str]) -> tuple[np.ndarray, int]:
    from rdkit import rdBase

    from src.fingerprints import fingerprint_bits, pack

    rdBase.DisableLog("rdApp.*")
    out = np.zeros((len(smiles), FP_BYTES), dtype=np.uint8)
    failed = 0
    for index, value in enumerate(smiles):
        bits = fingerprint_bits(value)
        if bits is None:
            failed += 1
        else:
            out[index] = pack(bits)
    return out, failed


def build(pool: Path, workers: int | None) -> dict:
    started = perf_counter()
    smiles = pq.read_table(pool, columns=["smiles"]).column(0).to_pylist()
    chunks = [smiles[i:i + CHUNK] for i in range(0, len(smiles), CHUNK)]
    with ProcessPoolExecutor(max_workers=workers) as executor:
        parts = list(executor.map(_chunk, chunks))
    fingerprints = np.concatenate([part for part, _ in parts]) if parts else np.zeros((0, FP_BYTES), np.uint8)
    np.save(pool.with_name("fingerprints.npy"), fingerprints)
    return {"rows": int(fingerprints.shape[0]), "failed": sum(f for _, f in parts),
            "bytes": int(fingerprints.nbytes), "seconds": round(perf_counter() - started, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=DATA / "pool/train-coconut-2026-09/pool.parquet")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(build(args.pool, args.workers), sort_keys=True))


if __name__ == "__main__":
    main()
