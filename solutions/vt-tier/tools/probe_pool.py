"""Follow-up probe: which pool identity does vt0 exclude on, and what do npar and tfmask count (Kaggle CPU)."""
from __future__ import annotations

import argparse
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem

from paths import MODELS, POOL, REFERENCE, dataset_file
from probe import MASS_TOL, metric_key, raw_key
from tier import TRANSFORMS, Tier, apply_transform, exact_mass, parent_mol, require_rdkit, smiles_form, write_json


def popcount(x: np.ndarray) -> np.ndarray:
    x = x.copy()
    n = np.zeros(len(x), np.uint8)
    while x.any():
        n += (x & 1).astype(np.uint8)
        x >>= 1
    return n


def npar_vs_popcount(ref, step=1_000_000):
    """Joint table of vt0 npar (capped at 6) and number of transform bits; rows with npar 1 show what npar counts."""
    table = np.zeros((7, 8), np.int64)
    for a in range(0, len(ref), step):
        npar = np.minimum(ref.arrays['npar'][a:a + step], 6)
        bits = np.minimum(popcount(np.asarray(ref.arrays['tfmask'][a:a + step])), 7)
        np.add.at(table, (npar, bits), 1)
    return {'rows_npar_by_popcount': table.tolist(),
            'npar_max': int(ref.arrays['npar'][:].max())}


def pool_raw_keys(smiles):
    keys = {}
    for i, s in enumerate(smiles):
        k = raw_key(s.encode('ascii'))
        if k:
            keys.setdefault(k, []).append(i)
    return keys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parents', type=int, default=2000)
    p.add_argument('--seed', type=int, default=2601124)
    args = p.parse_args()
    require_rdkit()
    t0 = time.monotonic()
    ref = Tier(dataset_file(REFERENCE, 'vt_mass.npy'), ('npar', 'tfmask', 'pc'))
    out = {'npar_popcount': npar_vs_popcount(ref)}
    write_json(args.out, out)
    print('npar/popcount table done', flush=True)
    meta = pq.read_table(dataset_file(POOL, 'pool_meta.parquet')).to_pydict()
    smiles = meta['smiles']
    raw_pool = pool_raw_keys(smiles)
    metric_pool = {k for k in meta['key'] if k}
    print(f'pool raw keys: {len(raw_pool)} distinct of {len(smiles)}; metric keys {len(metric_pool)}', flush=True)
    rng = random.Random(args.seed)
    rng.sample(range(len(ref)), min(3000, len(ref)))    # keep the stream aligned with probe.py: rows, windows, then parents
    rng.sample(range(len(ref)), min(150, len(ref)))
    parents = rng.sample(range(len(smiles)), args.parents)
    transform = apply_transform(dataset_file(MODELS, 'derive.py'))
    routes = []
    wanted = set()
    for pid in parents:
        mol = parent_mol(smiles[pid], 'stored')
        if mol is None:
            continue
        for bit, name in enumerate(TRANSFORMS):
            for rank, product in enumerate(transform(mol, name, max_products=64), 1):
                s = smiles_form(product, 'nonisomeric').encode('ascii')
                wanted.add(s)
                routes.append((pid, bit, rank, s, exact_mass(product)))
    print(f'{len(routes)} routes from {len(parents)} parents', flush=True)
    found = defaultdict(list)
    for i, s in ref.rows():
        if s in wanted:
            found[s].append(i)
    smiles_set = set(smiles)
    c, c_smiles = Counter(), Counter()
    per_parent = defaultdict(Counter)
    examples = defaultdict(list)
    first_parent = {}
    for pid, bit, rank, s, mass in routes:
        rk = raw_key(s)
        in_raw = rk in raw_pool
        in_smiles = s.decode('ascii') in smiles_set
        rows = [i for i in found.get(s, ()) if abs(ref.mass[i] - mass) <= MASS_TOL]
        hit = any(int(ref.arrays['tfmask'][i]) >> bit & 1 for i in rows)
        kind = 'in_vt0' if hit else 'smiles_only' if rows else 'absent'
        c[(in_raw, kind)] += 1
        c_smiles[(in_smiles, kind)] += 1
        per_parent[pid][(in_raw, kind)] += 1
        if kind == 'absent' and not in_raw and len(examples['absent_not_in_pool']) < 15:
            examples['absent_not_in_pool'].append([pid, TRANSFORMS[bit], rank, s.decode('ascii'), mass, rk])
        if kind == 'in_vt0' and in_raw and len(examples['in_vt0_and_in_pool']) < 15:
            examples['in_vt0_and_in_pool'].append([pid, TRANSFORMS[bit], rank, s.decode('ascii'), rk])
    out['routes_by_exact_pool_smiles_and_vt0'] = {f'smiles_in_pool={a}:{b}': n for (a, b), n in sorted(c_smiles.items())}
    out['routes_by_raw_pool_membership_and_vt0'] = {f'raw_in_pool={a}:{b}': n for (a, b), n in sorted(c.items())}
    out['parents_with_absent_eligible_route'] = sum(1 for k in per_parent.values() if k[(False, 'absent')])
    out['parents'] = len(per_parent)
    out['per_parent'] = [[pid, k[(False, 'in_vt0')], k[(False, 'absent')], k[(True, 'absent')] + k[(True, 'in_vt0')], k[(False, 'smiles_only')]]
                         for pid, k in sorted(per_parent.items())]
    out['examples'] = dict(examples)
    # metric-key membership of the rows that raw-key filtering would keep but vt0 lacks
    absent = [(pid, bit, s) for pid, bit, rank, s, mass in routes
              if raw_key(s) not in raw_pool and not found.get(s)]
    out['absent_not_in_raw_pool_routes'] = len(absent)
    sample = random.Random(1).sample(absent, min(300, len(absent)))
    out['absent_metric_key_in_pool_of_sample'] = [sum(metric_key(s) in metric_pool for _, _, s in sample), len(sample)]
    out['runtime_seconds'] = time.monotonic() - t0
    write_json(args.out, out)
    print('pool probe complete', flush=True)


if __name__ == '__main__':
    main()
