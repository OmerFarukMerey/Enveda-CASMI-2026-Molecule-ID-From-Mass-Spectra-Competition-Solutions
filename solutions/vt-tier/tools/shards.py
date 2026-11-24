"""Indexed Parquet shards, with one independently readable row group per hash partition."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zlib import crc32

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

BUCKETS = 64
BATCH = 16384


def bucket(token: bytes) -> int:
    return crc32(token) % BUCKETS


def interval(n: int, i: int, count: int) -> tuple[int, int]:
    if not 0 <= i < count:
        raise ValueError(f'Invalid shard {i} of {count}')
    return n * i // count, n * (i + 1) // count


def table_from_rows(schema: pa.Schema, rows: Iterable[tuple]) -> pa.Table:
    batches = []
    cols = [[] for _ in schema]
    for row in rows:
        for col, value in zip(cols, row, strict=True):
            col.append(value)
        if len(cols[0]) == BATCH:
            batches.append(pa.RecordBatch.from_arrays([pa.array(c, type=f.type) for c, f in zip(cols, schema)],
                                                       schema=schema))
            for col in cols:
                col.clear()
    if cols[0]:
        batches.append(pa.RecordBatch.from_arrays([pa.array(c, type=f.type) for c, f in zip(cols, schema)],
                                                   schema=schema))
    return pa.Table.from_batches(batches, schema=schema)


def write_parts(path: Path, table: pa.Table, order: tuple[str, ...] = ()) -> None:
    counts = np.bincount(table['bucket'].to_numpy(), minlength=BUCKETS).tolist()
    table = table.sort_by([(k, 'ascending') for k in ('bucket', *order)]).drop(['bucket'])
    table = table.replace_schema_metadata({b'partition_counts': json.dumps(counts).encode('ascii')})
    with pq.ParquetWriter(path, table.schema, compression='zstd', compression_level=3) as writer:
        start = 0
        for count in counts:
            if count:
                writer.write_table(table.slice(start, count), row_group_size=count)
                start += count


class Parts:
    def __init__(self, path: Path):
        self.file = pq.ParquetFile(path)
        counts = json.loads(self.file.schema_arrow.metadata[b'partition_counts'])
        self.groups = {}
        for part, count in enumerate(counts):
            if count:
                self.groups[part] = len(self.groups)
        if len(counts) != BUCKETS or len(self.groups) != self.file.num_row_groups:
            raise ValueError(f'Invalid partition index in {path}')

    def batches(self, part: int, columns: list[str] | None = None):
        if part in self.groups:
            yield from self.file.iter_batches(batch_size=BATCH, row_groups=[self.groups[part]],
                                              columns=columns, use_threads=False)

    def rows(self, part: int, columns: list[str] | None = None):
        for batch in self.batches(part, columns):
            yield from batch_rows(batch)


def batch_rows(batch: pa.RecordBatch):
    return zip(*(col.to_pylist() for col in batch.columns))


def parquet_rows(path: Path):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH, use_threads=False):
        yield from batch_rows(batch)


def map_jobs(fn, args, workers: int):
    if workers == 1:
        return list(map(fn, args))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        return list(pool.map(fn, args))


def cpu_count() -> int:
    return min(4, len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1))
