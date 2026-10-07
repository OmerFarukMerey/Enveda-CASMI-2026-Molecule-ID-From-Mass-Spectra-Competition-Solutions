"""Isomer evaluation panels: one spectrum-set query per held-out molecule, truth + up to 99 same-formula pool candidates.

Panels: np_b (H_B np-examples rows), holdout_b (validation.json structure_holdout, source lib and instrument of its query
row), xinst_a (H_A enveda-180 rows), val (VAL, the group's largest lib, 3,000 queries). Candidate order is a hash rank of
(query_id, ikey); selection never looks at any model score. Each candidate carries `in_train` (pool.in_train) and
`train_pos` (its ikey is a training positive, see training_positive_ikeys) so membership shortcuts can be measured.
"""
import os
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .splits import NP_LIB, XINST_LIB, alias_groups, alias_index, h, usable_mask

PANELS = ('np_b', 'holdout_b', 'xinst_a', 'val')
MAX_QUERY_ROWS = 16
MAX_CANDIDATES = 100
VAL_QUERIES = 3000
ROW_COLUMNS = ['row_index', 'group', 'ikey', 'ingest_lib', 'keep', 'instr', 'mode']

QUERY_SCHEMA = pa.schema([
    ('query_id', pa.string()), ('panel', pa.string()), ('group', pa.int32()), ('truth_ikey', pa.string()),
    ('formula', pa.string()), ('n_same_formula', pa.int32()), ('n_candidates', pa.int16()),
    ('n_spectra', pa.int16()), ('ingest_lib', pa.string()), ('mode', pa.int8()), ('row_indices', pa.list_(pa.int64())),
])
CANDIDATE_SCHEMA = pa.schema([
    ('query_id', pa.string()), ('order', pa.int16()), ('cand_ikey', pa.string()), ('pool_row', pa.int64()),
    ('is_truth', pa.bool_()), ('in_train', pa.bool_()), ('train_pos', pa.bool_()),
])


def training_positive_ikeys(out_dir):
    """Distinct non-null rows.ikey over train_rows.npy: every structure used as a training positive."""
    ikeys = pd.read_parquet(os.path.join(out_dir, 'rows.parquet'), columns=['ikey'])['ikey'].to_numpy(dtype=object)
    picked = ikeys[np.load(os.path.join(out_dir, 'train_rows.npy'))]
    return frozenset(k for k in picked.tolist() if isinstance(k, str))


class Pool:
    """Formula and ikey lookups over pool.parquet (rows of one formula are contiguous)."""

    def __init__(self, pool_df):
        self.ikeys = pool_df['ikey'].to_numpy(dtype=object)
        formulas = pool_df['formula'].to_numpy(dtype=object)
        self.row_of = {k: i for i, k in enumerate(self.ikeys)}
        self.formula = formulas
        self.in_train = pool_df['in_train'].to_numpy(dtype=bool)
        uniq, start, count = np.unique(formulas, return_index=True, return_counts=True)
        self.span = {f: (int(a), int(a + n)) for f, a, n in zip(uniq.tolist(), start, count)}


def _raw_queries(panel, usable, split, holdout, structures, instr_all):
    """(group, truth-group set, ingest_lib, row positions in `usable`) per query, or skip reasons."""
    by_group = usable.groupby('group', sort=True).indices
    lib = usable['ingest_lib'].to_numpy(dtype=object)
    instr = usable['instr'].to_numpy()
    out, skips = [], Counter()
    if panel == 'np_b':
        for g in sorted(split['H_B']):
            pos = by_group.get(g, np.empty(0, np.int64))
            pos = pos[lib[pos] == NP_LIB]
            if len(pos):
                out.append((g, {g}, NP_LIB, pos))
    elif panel == 'xinst_a':
        for g in sorted(split['H_A']):
            pos = by_group.get(g, np.empty(0, np.int64))
            pos = pos[lib[pos] == XINST_LIB]
            if len(pos):
                out.append((g, {g}, XINST_LIB, pos))
            else:
                skips['no_rows'] += 1
    elif panel == 'val':
        for g in sorted(split['VAL'], key=lambda g: h('Q', g)):
            pos = by_group.get(g, np.empty(0, np.int64))
            if not len(pos):
                skips['no_rows'] += 1
                continue
            libs = Counter(lib[pos].tolist())
            best = min(libs, key=lambda k: (-libs[k], k))
            out.append((g, {g}, best, pos[lib[pos] == best]))
    elif panel == 'holdout_b':
        index, seen = alias_index(structures), set()
        for entry in holdout:
            groups = alias_groups(entry['identity_aliases'], index)
            src, want_instr = entry['query']['source'], int(instr_all[entry['query']['row_index']])
            parts = [by_group[g] for g in sorted(groups) if g in by_group]
            pos = np.sort(np.concatenate(parts)) if parts else np.empty(0, np.int64)
            pos = pos[(lib[pos] == src) & (instr[pos] == want_instr)]
            if not groups or not len(pos):
                skips['no_rows'] += 1
                continue
            g = min(groups)
            if g in seen:
                skips['duplicate_group'] += 1
                continue
            seen.add(g)
            out.append((g, groups, src, pos))
    else:
        raise ValueError(f'unknown panel {panel!r}')
    return out, skips


def build_panel(panel, rows, n_peaks, split, pool, structures, train_pos, holdout=()):
    """(queries DataFrame, candidates DataFrame, skip Counter) for one panel; `train_pos` = training-positive ikeys."""
    usable = rows.loc[usable_mask(rows, n_peaks), ROW_COLUMNS].reset_index(drop=True)
    raw, skips = _raw_queries(panel, usable, split, holdout, structures, rows['instr'].to_numpy())
    row_index = usable['row_index'].to_numpy()
    ikeys = usable['ikey'].to_numpy(dtype=object)
    modes = usable['mode'].to_numpy()
    group_ikeys = structures.dropna(subset=['ikey']).groupby('group')['ikey'].agg(set).to_dict()
    queries, cands = [], []
    for g, groups, lib, pos in raw:
        if panel == 'val' and len(queries) >= VAL_QUERIES:
            break
        pos = pos[np.argsort(row_index[pos], kind='stable')][:MAX_QUERY_ROWS]
        qid = f'{panel}:{g}'
        counts = Counter(k for k in ikeys[pos].tolist() if isinstance(k, str))
        if not counts:
            skips['no_truth_ikey'] += 1
            continue
        truth = min(counts, key=lambda k: (-counts[k], k))
        if truth not in pool.row_of:
            skips['truth_not_in_pool'] += 1
            continue
        truth_row = pool.row_of[truth]
        formula = pool.formula[truth_row]
        lo, hi = pool.span[formula]
        excluded = set().union(*(group_ikeys.get(x, set()) for x in groups)) | {truth}
        others = [(h('C', qid, k), k, lo + i) for i, k in enumerate(pool.ikeys[lo:hi].tolist()) if k not in excluded]
        if not others:
            skips['single_candidate'] += 1
            continue
        others.sort()
        chosen = [(truth, truth_row)] + [(k, r) for _, k, r in others[:MAX_CANDIDATES - 1]]
        n_pos = int((modes[pos] == 1).sum())
        queries.append({
            'query_id': qid, 'panel': panel, 'group': g, 'truth_ikey': truth, 'formula': formula,
            'n_same_formula': len(others), 'n_candidates': len(chosen), 'n_spectra': len(pos), 'ingest_lib': lib,
            'mode': 1 if 2 * n_pos >= len(pos) else 0, 'row_indices': row_index[pos].astype(np.int64).tolist(),
        })
        cands.extend({'query_id': qid, 'order': o, 'cand_ikey': k, 'pool_row': r, 'is_truth': o == 0,
                      'in_train': bool(pool.in_train[r]), 'train_pos': k in train_pos}
                     for o, (k, r) in enumerate(chosen))
    q = pa.Table.from_pylist(queries, schema=QUERY_SCHEMA).to_pandas()
    c = pa.Table.from_pylist(cands, schema=CANDIDATE_SCHEMA).to_pandas()
    return q, c, skips


def swap_partners(query_ids, modes, panel):
    """Partner position per query for the spectrum-swap control (a derangement; needs at least two queries).

    Queries sorted by query_id; within each ion-mode group of size n >= 2, query i pairs with (i + k) mod n, where
    k = 1 + h('S', panel, mode) % (n - 1). Queries in singleton mode groups pair the same way among themselves when there
    are several; a lone one takes the query at hash rank h('S', panel, 'single') among all others.
    """
    query_ids, modes = list(query_ids), np.asarray(modes)
    if len(query_ids) < 2:
        raise ValueError(f'swap control needs at least two queries, panel {panel!r} has {len(query_ids)}')
    order = sorted(range(len(query_ids)), key=lambda i: query_ids[i])
    partner = np.full(len(query_ids), -1, np.int64)

    def cycle(members, key):
        k = 1 + h('S', panel, key) % (len(members) - 1)
        for j, i in enumerate(members):
            partner[i] = members[(j + k) % len(members)]

    singles = []
    for mode in sorted(set(modes.tolist())):
        members = [i for i in order if modes[i] == mode]
        if len(members) >= 2:
            cycle(members, mode)
        else:
            singles += members
    if len(singles) >= 2:
        cycle(sorted(singles, key=lambda i: query_ids[i]), 'single')
    elif singles:
        others = [i for i in order if i != singles[0]]
        partner[singles[0]] = others[h('S', panel, 'single') % len(others)]
    return partner


def write_panel(out_dir, name, queries, candidates):
    """Write <out>/panels/<name>.queries.parquet and .candidates.parquet (zstd); return their paths."""
    folder = os.path.join(out_dir, 'panels')
    os.makedirs(folder, exist_ok=True)
    paths = []
    for kind, df, schema in (('queries', queries, QUERY_SCHEMA), ('candidates', candidates, CANDIDATE_SCHEMA)):
        path = os.path.join(folder, f'{name}.{kind}.parquet')
        pq.write_table(pa.Table.from_pandas(df, schema=schema, preserve_index=False), path, compression='zstd')
        paths.append(path)
    return paths


def load_panel(out_dir, name):
    """(queries DataFrame, candidates DataFrame) of a written panel."""
    folder = os.path.join(out_dir, 'panels')
    return (pd.read_parquet(os.path.join(folder, f'{name}.queries.parquet')),
            pd.read_parquet(os.path.join(folder, f'{name}.candidates.parquet')))
