"""Follow-up probe: which product-size limit explains vt0's missing routes (Kaggle CPU)."""
from __future__ import annotations

import argparse
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from paths import MODELS, POOL, REFERENCE, dataset_file
from probe import MASS_TOL, raw_key
from probe_pool import pool_raw_keys
from tier import TRANSFORMS, Tier, apply_transform, exact_mass, parent_mol, require_rdkit, smiles_form, write_json

LIMITS = (60, 64, 70, 72, 73, 74, 75, 76, 78, 80, 90, 100)


def quantiles(values):
    a = np.asarray(values, float)
    return [float(x) for x in np.percentile(a, [0, 1, 50, 99, 100])] if len(a) else []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--parents', type=int, default=2000)
    p.add_argument('--seed', type=int, default=2601124)
    args = p.parse_args()
    require_rdkit()
    t0 = time.monotonic()
    ref = Tier(dataset_file(REFERENCE, 'vt_mass.npy'), ('npar', 'tfmask', 'pc'))
    meta = pq.read_table(dataset_file(POOL, 'pool_meta.parquet'), columns=['smiles']).to_pydict()
    smiles = meta['smiles']
    raw_pool = pool_raw_keys(smiles)
    rng = random.Random(args.seed)
    rng.sample(range(len(ref)), min(3000, len(ref)))
    rng.sample(range(len(ref)), min(150, len(ref)))
    parents = rng.sample(range(len(smiles)), args.parents)
    transform = apply_transform(dataset_file(MODELS, 'derive.py'))
    routes, wanted = [], set()
    for pid in parents:
        mol = parent_mol(smiles[pid], 'stored')
        for bit, name in enumerate(TRANSFORMS):
            for rank, product in enumerate(transform(mol, name, max_products=64), 1):
                s = smiles_form(product, 'nonisomeric').encode('ascii')
                wanted.add(s)
                feats = (product.GetNumHeavyAtoms(), exact_mass(product), len(s), rdMolDescriptors.CalcNumRings(product),
                         int(Chem.AddHs(product).GetNumAtoms()))
                routes.append((pid, bit, rank, s, feats, mol.GetNumHeavyAtoms()))
    print(f'{len(routes)} routes', flush=True)
    found = defaultdict(list)
    for i, s in ref.rows():
        if s in wanted:
            found[s].append(i)
    classes = defaultdict(list)
    for pid, bit, rank, s, feats, parent_heavy in routes:
        rk = raw_key(s)
        if rk in raw_pool:
            continue
        rows = [i for i in found.get(s, ()) if abs(ref.mass[i] - feats[1]) <= MASS_TOL
                and int(ref.arrays['tfmask'][i]) >> bit & 1]
        if rows:
            kind = 'in_vt0'
        else:
            lo, hi = ref.window(feats[1], MASS_TOL)
            same_key = hi - lo <= 4000 and any(raw_key(x) == rk for _, x in ref.rows(lo, hi))
            kind = 'absent_raw_key_present' if same_key else 'absent_raw_key_absent'
        classes[kind].append((pid, bit, rank, s.decode('ascii'), *feats, parent_heavy))
    out = {'routes_not_in_raw_pool': {k: len(v) for k, v in classes.items()}}
    names = ('heavy', 'mass', 'smiles_len', 'rings', 'atoms_with_h', 'parent_heavy')
    out['quantiles_min_p1_p50_p99_max'] = {k: {n: quantiles([r[4 + j] for r in v]) for j, n in enumerate(names)}
                                           for k, v in classes.items()}
    for feature_index, name in ((4, 'heavy'), (5, 'mass'), (6, 'smiles_len'), (8, 'atoms_with_h')):
        grid = LIMITS if name == 'heavy' else (np.arange(900, 1400, 25).tolist() if name == 'mass' else
                                               (150, 160, 170, 180, 200) if name == 'smiles_len' else
                                               (150, 180, 200, 250, 300, 400))
        out[f'limit_scan_{name}'] = {str(g): {
            'in_vt0_above': sum(r[feature_index] > g for r in classes['in_vt0']),
            'absent_raw_key_absent_at_or_below': sum(r[feature_index] <= g for r in classes['absent_raw_key_absent'])}
            for g in grid}
    out['examples_absent_raw_key_absent'] = classes['absent_raw_key_absent'][:20]
    out['examples_absent_raw_key_present'] = classes['absent_raw_key_present'][:20]
    out['runtime_seconds'] = time.monotonic() - t0
    write_json(args.out, out)
    print('cut probe complete', flush=True)


if __name__ == '__main__':
    main()
