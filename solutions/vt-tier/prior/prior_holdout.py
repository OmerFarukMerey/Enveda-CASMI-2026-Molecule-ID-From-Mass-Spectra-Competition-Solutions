"""Identify positive routes and sampled tier negatives touched by the held-out panel."""
from __future__ import annotations

import json
import multiprocessing as mp
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem

from generate import keep_row, products_for_parent, read_policy
from prior_features import pack_smiles, product_features, product_signature
from tier import apply_transform, inchi14, require_rdkit


def regenerate_keys(pool_smiles, held_parents, pool_mass, manifest, derive: Path) -> np.ndarray:
    """Recover products of held parents, including alternate parents lost during tier dedupe."""
    policy = read_policy(json.dumps(manifest['policy']))
    if policy.dedupe != 'raw_key':
        raise ValueError(f'Holdout ancestry requires raw-key tier dedupe, got {policy.dedupe}')
    transform = apply_transform(derive)
    limits = manifest['merge_size_limits']
    max_mass = limits.get('max_parent_mass')
    keys = set()
    stats = Counter()
    for parent in np.flatnonzero(held_parents):
        if max_mass is None or pool_mass[parent] <= max_mass:
            # No pool-token map needed: the only rows queried with these keys are already in the tier.
            rows, _, _ = products_for_parent(parent, pool_smiles[parent], policy, {}, transform, stats)
            keys.update(key for _, key, _, _, smile, *_ in rows if keep_row(smile, limits))
    return np.asarray(sorted(keys), dtype='S14')


def _matches_metric(job) -> list[int]:
    smiles, held_keys = job
    out = []
    for row, smile in smiles:
        mol = Chem.MolFromSmiles(smile.decode('ascii'))
        if mol is None:
            raise ValueError(f'Invalid SMILES on tier row {row}: {smile!r}')
        if inchi14(mol) in held_keys:
            out.append(row)
    return out


def _smiles_jobs(tier, rows, held_keys, batch=512):
    for start in range(0, len(rows), batch):
        yield [(int(r), tier.smiles(r)) for r in rows[start:start + batch]], held_keys


def tier_holdout(tier, rows, products, held_parents, held_keys, held_products, alt_keys, workers):
    """Drop sampled rows with a held product or *any* held parent, not merely the first parent."""
    first = held_parents[tier.arrays['parent'][rows]]
    raw_keys = np.load(tier.mass_file.with_name('vt_rawkey.npy'), mmap_mode='r', allow_pickle=False)
    if raw_keys.shape != (len(tier),) or raw_keys.dtype != np.dtype('S14'):
        raise ValueError('Tier raw-key side array is not row-aligned')
    alternate = np.isin(raw_keys[rows], alt_keys) & ~first
    removed = first | alternate
    held_signature = product_signature(held_products)
    check = np.isin(product_signature(products), held_signature) & ~removed
    candidate_rows = rows[check]
    jobs = _smiles_jobs(tier, candidate_rows, held_keys)
    if workers == 1:
        matched = [r for result in map(_matches_metric, jobs) for r in result]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                                 initializer=require_rdkit) as pool:
            matched = [r for result in pool.map(_matches_metric, jobs) for r in result]
    removed[np.searchsorted(rows, np.asarray(matched, dtype=rows.dtype))] = True
    return removed, {'first_parent': int(first.sum()), 'other_parent_only': int(alternate.sum()),
                     'product_only': len(matched), 'product_key_checks': len(candidate_rows)}


def holdout(pool, tier, rows, products, manifest, derive, selection, workers):
    """Use the panel's metric-key aliases and independently recover held-parent routes."""
    held_keys = set(selection['mass']) | set(selection['mkey'].values())
    pool_keys = np.asarray(pool['key'].to_pylist(), dtype='U14')
    held = np.isin(pool_keys, sorted(held_keys))
    missing = set(selection['mkey'].values()) - set(pool_keys[held])
    if missing:
        raise ValueError(f'Panel metric keys missing from pool: {sorted(missing)}')
    pool_smiles = pool['smiles'].to_pylist()
    held_products = product_features(*pack_smiles([pool_smiles[i].encode('ascii') for i in np.flatnonzero(held)]))
    alt_keys = regenerate_keys(pool_smiles, held, pool['mass'].to_numpy(), manifest, derive)
    excluded, counts = tier_holdout(tier, rows, products, held, held_keys, held_products, alt_keys, workers)
    return held, excluded, {**counts, 'selection_entries': len(selection['mass']),
                            'selection_metric_keys': len(set(selection['mkey'].values())),
                            'held_pool_rows': int(held.sum()), 'held_parent_generated_keys': len(alt_keys)}
