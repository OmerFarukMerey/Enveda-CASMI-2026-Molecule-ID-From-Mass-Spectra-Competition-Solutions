"""Train FPNet from the shared spectrum cache with structure-disjoint validation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.paths import DATA, RAW
from tools.build_validation import check_manifest
from tools.evaluate_xinst import select_panel, xinst_filter
from src.fingerprints import FP_BITS
from src.fpnet import DENSE_DIM, FPNet, featurize, fp_scores, save_model
from src.pool import load_pool

TRAIN = RAW / "train.parquet"
POOL = DATA / "pool/train-coconut-2026-09/pool.parquet"
MANIFEST = DATA / "analysis/validation.json"
FEATURE_COLUMNS = ["ingest_lib", "inchikey14", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
CACHE_VERSION = 1


def _under_data(path: Path) -> bool:
    return (Path.cwd() / "data").resolve() in path.resolve().parents


def _group_features(group: int, cache: Path) -> tuple[int, int, int]:
    """Stream one parquet row group into raw arrays and a small metadata parquet."""
    parquet = pq.ParquetFile(TRAIN)
    prefix = cache / f"group-{group:03d}"
    rows = nnz = 0
    with (
        prefix.with_suffix(".indices.bin").open("wb") as indices_file,
        prefix.with_suffix(".values.bin").open("wb") as values_file,
        prefix.with_suffix(".dense.bin").open("wb") as dense_file,
        prefix.with_suffix(".ok.bin").open("wb") as ok_file,
        prefix.with_suffix(".indptr.bin").open("wb") as indptr_file,
    ):
        writer = pq.ParquetWriter(prefix.with_suffix(".parquet"), pa.schema([
            ("keys", pa.string()), ("sources", pa.string()),
        ]))
        np.asarray([0], dtype=np.int64).tofile(indptr_file)
        try:
            for batch in parquet.iter_batches(
                row_groups=[group], columns=FEATURE_COLUMNS, batch_size=256, use_threads=False,
            ):
                columns = [batch.column(i).to_pylist() for i in range(6)]
                part_indices: list[np.ndarray] = []
                part_values: list[np.ndarray] = []
                part_dense = np.zeros((batch.num_rows, DENSE_DIM), dtype=np.float16)
                part_ok = np.zeros(batch.num_rows, dtype=np.bool_)
                part_ptr = np.empty(batch.num_rows, dtype=np.int64)
                for local in range(batch.num_rows):
                    feature = featurize(columns[3][local], columns[2][local], columns[4][local], columns[5][local])
                    if feature is not None:
                        index, value, dense = feature
                        part_indices.append(index)
                        part_values.append(value.astype(np.float16))
                        part_dense[local] = dense
                        part_ok[local] = True
                        nnz += index.size
                    part_ptr[local] = nnz
                if part_indices:
                    np.concatenate(part_indices).tofile(indices_file)
                    np.concatenate(part_values).tofile(values_file)
                part_dense.tofile(dense_file)
                part_ok.tofile(ok_file)
                part_ptr.tofile(indptr_file)
                writer.write_table(pa.table({"keys": columns[1], "sources": columns[0]}))
                rows += batch.num_rows
        finally:
            writer.close()
    return group, rows, nnz


def _cache_paths(cache: Path) -> dict[str, Path]:
    return {name: cache / f"{name}.npy" for name in ("indptr", "indices", "values", "dense", "ok")}


def build_cache(cache: Path) -> dict:
    started = perf_counter()
    paths = _cache_paths(cache)
    marker = cache / "cache.json"
    if marker.exists() and (cache / "metadata.parquet").exists() and all(path.exists() for path in paths.values()):
        summary = json.loads(marker.read_text())
        print(json.dumps({"feature_cache": "reused", **summary}, sort_keys=True), flush=True)
        return summary
    cache.mkdir(parents=True, exist_ok=True)
    parquet = pq.ParquetFile(TRAIN)
    workers = min(4, os.cpu_count() or 1, parquet.num_row_groups)
    parts: list[tuple[int, int, int]] = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_group_features, group, cache) for group in range(parquet.num_row_groups)]
        for future in as_completed(futures):
            part = future.result()
            parts.append(part)
            print(json.dumps({"cache_group": part[0] + 1, "groups": parquet.num_row_groups,
                              "elapsed_seconds": round(perf_counter() - started, 1)}), flush=True)
    parts.sort()
    rows = sum(item[1] for item in parts)
    nnz = sum(item[2] for item in parts)
    if rows != parquet.metadata.num_rows:
        raise ValueError("Feature cache row count differs from training parquet")
    arrays = {
        "indptr": np.lib.format.open_memmap(paths["indptr"], mode="w+", dtype=np.int64, shape=(rows + 1,)),
        "indices": np.lib.format.open_memmap(paths["indices"], mode="w+", dtype=np.int32, shape=(nnz,)),
        "values": np.lib.format.open_memmap(paths["values"], mode="w+", dtype=np.float16, shape=(nnz,)),
        "dense": np.lib.format.open_memmap(paths["dense"], mode="w+", dtype=np.float16, shape=(rows, DENSE_DIM)),
        "ok": np.lib.format.open_memmap(paths["ok"], mode="w+", dtype=np.bool_, shape=(rows,)),
    }
    row_start = entry_start = 0
    metadata_writer = pq.ParquetWriter(cache / "metadata.parquet", pa.schema([
        ("keys", pa.string()), ("sources", pa.string()),
    ]))
    try:
        for group, count, entries in parts:
            prefix = cache / f"group-{group:03d}"
            pointers = np.fromfile(prefix.with_suffix(".indptr.bin"), dtype=np.int64)
            if pointers.size != count + 1 or pointers[-1] != entries:
                raise ValueError(f"Feature group {group} has invalid offsets")
            arrays["indptr"][row_start:row_start + count] = pointers[:-1] + entry_start
            for name, dtype, start, length in (
                ("indices", np.int32, entry_start, entries),
                ("values", np.float16, entry_start, entries),
                ("dense", np.float16, row_start * DENSE_DIM, count * DENSE_DIM),
                ("ok", np.bool_, row_start, count),
            ):
                source = np.fromfile(prefix.with_suffix(f".{name}.bin"), dtype=dtype)
                if source.size != length:
                    raise ValueError(f"Feature group {group} has invalid {name} size")
                arrays[name].reshape(-1)[start:start + length] = source
            for batch in pq.ParquetFile(prefix.with_suffix(".parquet")).iter_batches():
                metadata_writer.write_batch(batch)
            row_start += count
            entry_start += entries
    finally:
        metadata_writer.close()
    arrays["indptr"][-1] = nnz
    for array in arrays.values():
        array.flush()
    del arrays
    for group, _, _ in parts:
        prefix = cache / f"group-{group:03d}"
        for suffix in ("indices.bin", "values.bin", "dense.bin", "ok.bin", "indptr.bin", "parquet"):
            prefix.with_suffix(f".{suffix}").unlink()
    size = sum(path.stat().st_size for path in paths.values()) + (cache / "metadata.parquet").stat().st_size
    summary = {"rows": rows, "nonzero_features": nnz, "bytes": size,
               "seconds": round(perf_counter() - started, 1), "version": CACHE_VERSION}
    marker.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"feature_cache": "built", **summary}, sort_keys=True), flush=True)
    return summary


class FeatureCache:
    def __init__(self, path: Path) -> None:
        self.indptr = np.load(path / "indptr.npy", mmap_mode="r")
        self.indices = np.load(path / "indices.npy", mmap_mode="r")
        self.values = np.load(path / "values.npy", mmap_mode="r")
        self.dense = np.load(path / "dense.npy", mmap_mode="r")
        self.ok = np.load(path / "ok.npy", mmap_mode="r")

    def batch(self, rows: np.ndarray, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = np.sort(rows)
        starts = np.asarray(self.indptr[rows], dtype=np.int64)
        ends = np.asarray(self.indptr[rows + 1], dtype=np.int64)
        lengths = ends - starts
        offsets = np.empty(rows.size, dtype=np.int64)
        offsets[0] = 0
        offsets[1:] = np.cumsum(lengths[:-1])
        total = int(lengths.sum())
        indices = np.empty(total, dtype=np.int64)
        values = np.empty(total, dtype=np.float32)
        for position, (start, end) in enumerate(zip(starts, ends)):
            target = int(offsets[position])
            size = int(end - start)
            indices[target:target + size] = self.indices[start:end]
            values[target:target + size] = self.values[start:end]
        dense = np.asarray(self.dense[rows], dtype=np.float32)
        return (
            torch.as_tensor(indices, device=device), torch.as_tensor(offsets, device=device),
            torch.as_tensor(values, device=device), torch.as_tensor(dense, device=device),
        )


def eligible_rows(
    cache: FeatureCache, cache_dir: Path, rule: str, manifest: dict, seed: int,
    pool_path: Path, val_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pool = load_pool(pool_path)
    key_to_pool = {str(pool.key14[i]): int(i) for i in np.flatnonzero(pool.in_train)}
    allowed = None
    if rule == "proxy":
        _, union = select_panel(TRAIN, manifest, pool_path, manifest["seed"])
        allowed = xinst_filter(manifest, union)
        print(json.dumps({"proxy_panel_aliases": len(union)}), flush=True)
    val_by_key: dict[str, bool] = {}
    train_rows: list[int] = []
    val_rows: list[int] = []
    label_rows = np.full(len(cache.ok), -1, dtype=np.int32)
    offset = 0
    parquet = pq.ParquetFile(cache_dir / "metadata.parquet")
    for batch in parquet.iter_batches(batch_size=65536):
        keys = batch.column(0).to_pylist()
        sources = batch.column(1).to_pylist()
        for local, (key, source) in enumerate(zip(keys, sources)):
            row = offset + local
            if not cache.ok[row] or not isinstance(key, str):
                continue
            label = key_to_pool.get(key)
            if label is None or (allowed is not None and not allowed(row, key, source)):
                continue
            label_rows[row] = label
            is_val = val_by_key.get(key)
            if is_val is None:
                digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
                is_val = int.from_bytes(digest[:8], "big") / 2**64 < val_fraction
                val_by_key[key] = is_val
            (val_rows if is_val else train_rows).append(row)
        offset += batch.num_rows
    if offset != len(cache.ok):
        raise ValueError("Feature metadata length differs from feature arrays")
    return np.asarray(train_rows, dtype=np.int64), np.asarray(val_rows, dtype=np.int64), label_rows


def _labels(packed: np.ndarray, label_rows: np.ndarray, rows: np.ndarray, device: str) -> torch.Tensor:
    bits = np.unpackbits(packed[label_rows[rows]], axis=1, count=FP_BITS).astype(np.float32)
    return torch.as_tensor(bits, device=device)


@torch.inference_mode()
def validation_loss(
    model: FPNet, cache: FeatureCache, rows: np.ndarray, label_rows: np.ndarray,
    packed: np.ndarray, batch_size: int, device: str,
) -> float:
    model.eval()
    total = 0.0
    for start in range(0, rows.size, batch_size):
        part = rows[start:start + batch_size]
        logits = model(*cache.batch(part, device))
        target = _labels(packed, label_rows, part, device)
        total += float(F.binary_cross_entropy_with_logits(logits, target, reduction="sum").item())
    return total / (rows.size * FP_BITS)


@torch.inference_mode()
def retrieval_metrics(
    model: FPNet, cache: FeatureCache, rows: np.ndarray, label_rows: np.ndarray,
    packed: np.ndarray, batch_size: int, device: str, seed: int,
) -> dict:
    rng = np.random.default_rng(seed + 1)
    chosen = rng.choice(rows, size=min(2000, rows.size), replace=False)
    ranks: list[int] = []
    model.eval()
    for start in range(0, chosen.size, batch_size):
        part = np.sort(chosen[start:start + batch_size])
        logits = model(*cache.batch(part, device)).cpu().numpy()
        for row, z in zip(part, logits):
            truth = int(label_rows[row])
            distractors = rng.integers(0, len(packed), size=1000)
            candidates = np.concatenate((packed[distractors], packed[truth:truth + 1]))
            scores = fp_scores(z, candidates)
            ranks.append(1 + int(np.count_nonzero(scores[:-1] > scores[-1])))
    rank_array = np.asarray(ranks)
    return {"retrieval_spectra": len(ranks), "retrieval_candidates": 1001,
            "top1": float(np.mean(rank_array == 1)), "top10": float(np.mean(rank_array <= 10)),
            "mean_rank_percentile": float(np.mean(1.0 - (rank_array - 1) / 1000.0))}


def train(args: argparse.Namespace) -> dict:
    if not _under_data(args.output) or not _under_data(args.cache):
        raise ValueError("Model and feature cache must be written under data/")
    if args.batch <= 0 or args.max_minutes <= 0 or not 0 < args.val_fraction < 1:
        raise ValueError("batch and max-minutes must be positive; val-fraction must be between zero and one")
    torch.manual_seed(args.seed)
    device = "mps" if args.device == "auto" and torch.backends.mps.is_available() else (
        "cpu" if args.device == "auto" else args.device
    )
    cache_summary = build_cache(args.cache)
    cache = FeatureCache(args.cache)
    manifest = json.loads(MANIFEST.read_text())
    check_manifest(manifest)
    train_rows, val_rows, label_rows = eligible_rows(
        cache, args.cache, args.rule, manifest, args.seed, POOL, args.val_fraction,
    )
    if train_rows.size == 0 or val_rows.size == 0:
        raise ValueError("Both training and validation require eligible spectra")
    print(json.dumps({"rule": args.rule, "eligible_rows": int(train_rows.size + val_rows.size),
                      "train_rows": int(train_rows.size), "val_rows": int(val_rows.size),
                      "device": device}, sort_keys=True), flush=True)
    packed = np.load(POOL.with_name("fingerprints.npy"), mmap_mode="r")
    model = FPNet(args.hidden, args.blocks).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    started = perf_counter()
    deadline = started + args.max_minutes * 60
    next_eval = started + 600
    next_progress = started + 60
    steps = 0
    best = math.inf
    best_step = 0
    epoch = 0
    config = {"hidden": args.hidden, "blocks": args.blocks, "dropout": 0.2,
              "seed": args.seed, "rule": args.rule, "fp_bits": FP_BITS}
    args.output.mkdir(parents=True, exist_ok=True)
    while perf_counter() < deadline:
        epoch += 1
        permutation = rng.permutation(train_rows)
        for start in range(0, permutation.size, args.batch):
            if perf_counter() >= deadline:
                break
            part = np.sort(permutation[start:start + args.batch])
            fraction = min(1.0, (perf_counter() - started) / (args.max_minutes * 60))
            warmup = min(1.0, max(fraction, 1e-6) / 0.01)
            lr = args.lr * warmup * (0.5 + 0.5 * math.cos(math.pi * fraction))
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(*cache.batch(part, device))
            target = _labels(packed, label_rows, part, device)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            steps += 1
            now = perf_counter()
            if now >= next_progress:
                print(json.dumps({"elapsed_minutes": round((now - started) / 60, 2),
                                  "epoch": epoch, "step": steps, "train_bce": round(float(loss.item()), 6),
                                  "lr": round(lr, 8)}, sort_keys=True), flush=True)
                next_progress = now + 60
            if now >= next_eval:
                current = validation_loss(model, cache, val_rows, label_rows, packed, args.batch, device)
                if current < best:
                    best, best_step = current, steps
                    save_model(model, args.output, config)
                print(json.dumps({"elapsed_minutes": round((perf_counter() - started) / 60, 2),
                                  "step": steps, "val_bce": round(current, 6),
                                  "best_val_bce": round(best, 6)}, sort_keys=True), flush=True)
                next_eval = perf_counter() + 600
    current = validation_loss(model, cache, val_rows, label_rows, packed, args.batch, device)
    if current < best:
        best, best_step = current, steps
        save_model(model, args.output, config)
    model.load_state_dict(torch.load(args.output / "model.pt", map_location=device, weights_only=True))
    retrieval = retrieval_metrics(model, cache, val_rows, label_rows, packed, args.batch, device, args.seed)
    metrics = {"config": {**config, "batch": args.batch, "lr": args.lr,
                          "max_minutes": args.max_minutes, "val_fraction": args.val_fraction},
               "device": device, "eligible_rows": int(train_rows.size + val_rows.size),
               "train_rows": int(train_rows.size), "val_rows": int(val_rows.size),
               "training_steps": steps, "best_step": best_step, "validation_bce": best,
               "elapsed_seconds": round(perf_counter() - started, 1), "feature_cache": cache_summary,
               **retrieval}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, sort_keys=True), flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", choices=("proxy", "all"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, default=DATA / "fpnet/features")
    parser.add_argument("--max-minutes", type=float, default=120)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    args = parser.parse_args()
    if args.output is None:
        args.output = DATA / "fpnet" / args.rule
    train(args)


if __name__ == "__main__":
    main()
