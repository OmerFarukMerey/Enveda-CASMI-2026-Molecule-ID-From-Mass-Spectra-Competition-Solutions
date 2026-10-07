"""Structure holdouts (H_B, H_A, VAL), the training-row mask and the negative-pool mask, all by deterministic hash rank.

H_B: every group with an 'enveda-np-examples' row plus the groups of every validation.json structure_holdout entry.
H_A: up to 2,000 other groups with usable 'enveda-180' and usable non-timsTOF rows; only their timsTOF rows leave training.
VAL: ~2% of the remaining groups with usable rows. No H_B/VAL structure (by ikey) may serve as a negative.
"""
import hashlib
import json
import os

import numpy as np

from .constants import MIN_PEAKS, SEED, TIMSTOF_LIBS

NP_LIB = 'enveda-np-examples'
XINST_LIB = 'enveda-180'
H_A_SIZE = 2000
VAL_PERCENT = 2
ROW_COLUMNS = ['row_index', 'group', 'ikey', 'ingest_lib', 'keep', 'instr']
SET_KEYS = ('H_B', 'H_A', 'VAL', 'neg_exclude_ikeys')


def h(*parts):
    """Deterministic hash rank of (SEED, *parts); smaller = earlier."""
    text = ':'.join(map(str, (SEED,) + parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')


def sha256_file(path):
    """Hex sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def peak_counts(out_dir):
    """Peaks per train row (row-aligned with rows.parquet) from <out>/peaks/offsets.npy."""
    return np.diff(np.load(os.path.join(out_dir, 'peaks', 'offsets.npy')))


def load_holdout(manifest_path):
    """The structure_holdout entries of a validation manifest."""
    with open(manifest_path) as f:
        return json.load(f)['structure_holdout']


def usable_mask(rows, n_peaks):
    """Rows kept by cleaning with at least MIN_PEAKS peaks."""
    return rows['keep'].to_numpy(dtype=bool) & (np.asarray(n_peaks) >= MIN_PEAKS)


def alias_index(structures):
    """{inchikey14 or ikey: set of groups} over a structures table."""
    index = {}
    for col in ('inchikey14', 'ikey'):
        for key, g in zip(structures[col].tolist(), structures['group'].tolist()):
            if isinstance(key, str):
                index.setdefault(key, set()).add(int(g))
    return index


def alias_groups(aliases, structures):
    """Groups whose structure inchikey14 or ikey equals any alias (union of all matches).

    `structures` is the structures table or its precomputed alias_index (use the index when mapping many entries).
    """
    index = structures if isinstance(structures, dict) else alias_index(structures)
    return set().union(*(index.get(a, set()) for a in aliases))


def compute_split(structures, rows, n_peaks, holdout):
    """Split dict (H_B, H_A, VAL, neg_exclude_ikeys as sorted lists, plus counts) from in-memory tables."""
    usable = usable_mask(rows, n_peaks)
    group = rows['group'].to_numpy()
    lib = rows['ingest_lib'].to_numpy(dtype=object)

    np_groups = {int(g) for g in np.unique(group[lib == NP_LIB])}
    index = alias_index(structures)
    holdout_groups, unmapped, per_source = set(), 0, {}
    for entry in holdout:
        found = alias_groups(entry['identity_aliases'], index)
        src = per_source.setdefault(entry['query']['source'], {'entries': 0, 'unmapped': 0, 'groups': set()})
        src['entries'] += 1
        src['groups'] |= found
        if not found:
            unmapped += 1
            src['unmapped'] += 1
        holdout_groups |= found
    h_b = np_groups | holdout_groups

    timstof = np.isin(lib, TIMSTOF_LIBS)
    with_180 = set(np.unique(group[usable & (lib == XINST_LIB)]).tolist())
    with_other = set(np.unique(group[usable & ~timstof]).tolist())
    eligible_a = sorted((with_180 & with_other) - h_b)
    h_a = set(sorted(eligible_a, key=lambda g: h('A', g))[:H_A_SIZE])

    usable_groups = set(np.unique(group[usable]).tolist())
    val = {g for g in usable_groups - h_b - h_a if h('V', g) % 100 < VAL_PERCENT}

    excluded = structures['group'].isin(h_b | val) & structures['ikey'].notna()
    neg_exclude = sorted(set(structures.loc[excluded, 'ikey']))
    counts = {
        'groups_total': int(structures['group'].nunique()),
        'H_B': len(h_b), 'H_B_np_examples': len(np_groups), 'H_B_holdout': len(holdout_groups),
        'H_B_holdout_by_source': {s: {'entries': v['entries'], 'groups': len(v['groups']), 'unmapped': v['unmapped']}
                                  for s, v in sorted(per_source.items())},
        'holdout_entries': len(holdout), 'holdout_unmapped': unmapped,
        'H_A_eligible': len(eligible_a), 'H_A': len(h_a), 'VAL': len(val),
        'neg_exclude_ikeys': len(neg_exclude),
    }
    return {'seed': SEED, 'H_B': sorted(int(g) for g in h_b), 'H_A': sorted(int(g) for g in h_a),
            'VAL': sorted(int(g) for g in val), 'neg_exclude_ikeys': neg_exclude, 'counts': counts}


def load_split(path):
    """split.json with H_B/H_A/VAL/neg_exclude_ikeys as frozensets."""
    with open(path) as f:
        split = json.load(f)
    for key in SET_KEYS:
        split[key] = frozenset(split[key])
    return split


def training_mask(rows_df, split, n_peaks):
    """Usable rows outside H_B ∪ VAL, minus the TIMSTOF_LIBS rows of H_A groups."""
    group = rows_df['group'].to_numpy()
    held = np.isin(group, sorted(split['H_B'] | split['VAL']))
    xinst = np.isin(group, sorted(split['H_A'])) & np.isin(rows_df['ingest_lib'].to_numpy(dtype=object), TIMSTOF_LIBS)
    return usable_mask(rows_df, n_peaks) & ~held & ~xinst


def negative_mask(pool_df, split):
    """Pool rows usable as negatives: ikey not among the H_B ∪ VAL structures."""
    return ~pool_df['ikey'].isin(split['neg_exclude_ikeys']).to_numpy()


def check_invariants(rows_df, split, n_peaks, train_rows, structures, pool_df=None):
    """List of violated split invariants (empty = all hold) for an on-disk train_rows array."""
    errors = []
    train_rows = np.asarray(train_rows, dtype=np.int64)
    expected = np.flatnonzero(training_mask(rows_df, split, n_peaks)).astype(np.int64)
    if not np.array_equal(train_rows, expected):
        errors.append(f'train_rows differs from training_mask ({len(train_rows)} vs {len(expected)} rows)')
    if len(train_rows) and (train_rows.min() < 0 or train_rows.max() >= len(rows_df)):
        return errors + ['train_rows has out-of-range indices']
    sub = rows_df.iloc[train_rows]
    group = sub['group'].to_numpy()
    n_held = int(np.isin(group, sorted(split['H_B'] | split['VAL'])).sum())
    if n_held:
        errors.append(f'{n_held} training rows belong to H_B ∪ VAL groups')
    n_xinst = int((np.isin(group, sorted(split['H_A']))
                   & np.isin(sub['ingest_lib'].to_numpy(dtype=object), TIMSTOF_LIBS)).sum())
    if n_xinst:
        errors.append(f'{n_xinst} training rows are timsTOF rows of H_A groups')
    held_ikeys = set(structures.loc[structures['group'].isin(split['H_B'] | split['VAL']), 'ikey'].dropna())
    if held_ikeys - split['neg_exclude_ikeys']:
        errors.append('neg_exclude_ikeys misses H_B ∪ VAL structure ikeys')
    if pool_df is not None:
        leaked = int(pool_df.loc[negative_mask(pool_df, split), 'ikey'].isin(held_ikeys).sum())
        if leaked:
            errors.append(f'{leaked} negative-eligible pool ikeys belong to H_B ∪ VAL structures')
    return errors
