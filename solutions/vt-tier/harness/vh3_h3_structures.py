"""vh3 stage 1 of the H3 selection (structures only): which held-out pool structures are one-step derivatives of another pool structure.

H3 simulates class 3 for the virtual tier: a hidden answer that is NOT in the pool, but one tier-transform away from a pool
structure. We cannot remove structures from the engines' pool, so we take fold-0 structures (never seen by fpnet_fold0) that
the pool marks as train structures and that ARE a product of some other pool structure P under one of the 45 tier
transforms (`casmi/derive.py` of the pipeline; names = `casmi26-vt0/vt_tf_names.json`).

Method (no forward enumeration of the 710,701 parents): for every candidate T apply the 45 transforms to T itself; a product N
whose mass, formula and plain InChIKey-14 equal a pool row's is a *neighbour* in the pool; then P (the
pool row) is verified FORWARD: the 45 transforms applied to P's pool SMILES must reproduce T's metric key. A T is kept if at
least one verified parent exists. Parents that only exist through a transform without an inverse in the table (e.g. caffeoyl_O)
are not found, so the list is a subset of the tier's pool-hit side file `vt_poolhit_*.npy`, never a superset (verified forward).

Metric key = tautomer-canonical InChIKey-14 (RDKit 2026.03.3), as `casmi.chem.score_key`.
Input : pool_meta.parquet (ahmedberatozer/casmi26-v2-pool), split.parquet (dmitriigluzdov/casmi26-fold-safe-fpnet),
        casmi/derive.py (ahmedberatozer/casmi26-v4b-models/code).
Output: JSON {"candidates": [{key, ik14, row, src, smiles, parents: [{row, key, tfs}]}], "stats": ...}
usage : python solutions/vt-tier/harness/vh3_h3_structures.py --out scratch/vt-tier/h3_structures.json [--workers 10] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

TF45 = ['hydroxyl_arom', 'hydroxyl_aliph', 'hydroxyl_ch', 'methyl_O', 'methyl_N', 'methyl_c', 'methoxy_arom', 'acetyl_O', 'acetyl_N',
        'malonyl_O', 'hexose_O', 'pentose_O', 'deoxyhexose_O', 'glucuronyl_O', 'hexose_C', 'sulfate_O', 'prenyl_c', 'prenyl_O',
        'ethyl_O', 'hydrogenate_CC', 'hydrogenate_CO', 'dehydrogenate', 'oxidize_CHOH', 'carboxyl_c', 'carboxyl_CH3', 'amine_c',
        'chloro_c', 'coumaroyl_O', 'feruloyl_O', 'caffeoyl_O', 'galloyl_O', 'benzoyl_O', 'demethyl_O', 'demethyl_N',
        'dehydroxyl_arom', 'dehydroxyl_aliph', 'deacetyl_O', 'dehexose', 'depentose', 'dedeoxyhexose', 'demalonyl', 'desulfate',
        'deprenyl', 'decarboxyl', 'demethoxy']
TAUT_MAX = 300              # RDKit's default is 1000 / 1000: capped, a huge enumeration can only make us miss a parent, never invent one
LIMIT_S = 10                # seconds per candidate (a tautomer enumeration of a large sugar can take minutes)
MASS_TOL = 5e-4            # Da: a product and a pool row of the same formula agree to ~1e-9; this only bounds the lookup window
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
_G = {}


def metric_key(mol, taut):
    """Tautomer-canonical InChIKey-14 of an RDKit mol (None when RDKit fails)."""
    from rdkit import Chem
    try:
        k = Chem.MolToInchiKey(taut.Canonicalize(mol))
        return k[:14] if k else None
    except Exception:
        return None


def _init(code_dir, pool_path):
    sys.path.insert(0, str(code_dir))
    import pandas as pd
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from casmi import derive
    RDLogger.DisableLog('rdApp.*')
    assert set(derive._TRANSFORMS) == {*TF45, 'dehexose2'}, 'the derive.py table is not the 45 tier transforms'
    pm = pd.read_parquet(pool_path, columns=['key', 'smiles', 'formula', 'mass', 'src'])
    assert (np.diff(pm['mass'].to_numpy()) >= 0).all(), 'pool_meta is expected to be mass-sorted'
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(TAUT_MAX); taut.SetMaxTransforms(TAUT_MAX)      # a C++ enumeration cannot be interrupted by the alarm
    _G.update(apply=derive.apply_transform, taut=taut, mass=pm['mass'].to_numpy(),
              key=pm['key'].tolist(), smiles=pm['smiles'].tolist(), formula=pm['formula'].tolist())


def _plain(g, r):
    """Plain InChIKey-14 of pool row r (cached per worker)."""
    from rdkit import Chem
    c = g.setdefault('plain', {})
    if r not in c:
        m = Chem.MolFromSmiles(g['smiles'][r])
        c[r] = Chem.MolToInchiKey(m)[:14] if m is not None else None
    return c[r]


def find_parents(row, apply=None, taut=None, pool=None):
    """Verified pool parents of the pool structure at `row`: [{row, key, tfs}] (tfs = tier transforms P -> T), sorted by row."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    g = pool or _G
    apply, taut = apply or g['apply'], taut or g['taut']
    t_mol = Chem.MolFromSmiles(g['smiles'][row])
    t_key, t_form = g['key'][row], g['formula'][row]
    if t_mol is None:
        return []
    near, seen = {}, set()
    for name in TF45:                                   # 1. neighbours of T inside the pool (inverse side)
        for m in apply(t_mol, name, max_products=64):
            mass = Descriptors.ExactMolWt(m)
            a, b = np.searchsorted(g['mass'], [mass - MASS_TOL, mass + MASS_TOL])
            if b <= a:
                continue
            form = rdMolDescriptors.CalcMolFormula(m)
            rows = [r for r in range(a, b) if g['formula'][r] == form and r != row]
            if not rows:
                continue
            smi = Chem.MolToSmiles(m)
            if smi in seen:
                continue
            seen.add(smi)
            # plain InChIKey-14 (fast) instead of the tautomer-canonical key (0.1 s per 500 Da product): a product that is only
            # a tautomer of a pool structure is missed, never mistaken for one; the forward check below uses the metric key
            k = Chem.MolToInchiKey(m)[:14]
            for r in rows:
                if g['key'][r] != t_key and _plain(g, r) == k:
                    near[r] = True
    out = []
    for r in sorted(near):                              # 2. forward verification P -> T
        p_mol = Chem.MolFromSmiles(g['smiles'][r])
        if p_mol is None:
            continue
        tfs = []
        for name in TF45:
            for m in apply(p_mol, name, max_products=64):
                if rdMolDescriptors.CalcMolFormula(m) == t_form and metric_key(m, taut) == t_key:
                    tfs.append(name)
                    break
        if tfs:
            out.append(dict(row=int(r), key=g['key'][r], tfs=tfs))
    return out


class _Slow(Exception):
    pass


def _alarm(sig, frm):
    raise _Slow()


def _work(row):
    """find_parents under a wall-clock limit: one pathological tautomer enumeration must not stall the pool (the row is reported as skipped)."""
    import signal
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(LIMIT_S)
    try:
        return row, find_parents(row)
    except _Slow:
        return row, None
    finally:
        signal.alarm(0)


def candidate_rows(pool_meta, split, mass_lo=0.0, mass_hi=1e9):
    """Pool rows of structures in train (src 1 or 3) that fold 0 of the fold-safe FPNet never saw (`hold`), mass_lo <= mass <= mass_hi."""
    hold = split.loc[split['fold'] == 'hold']
    keys = set(hold['key']) | set(hold['inchikey14'])
    m = pool_meta['src'].isin([1, 3]) & pool_meta['key'].isin(keys) & pool_meta['mass'].between(mass_lo, mass_hi)
    return np.flatnonzero(m.to_numpy())


def main():
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    d = REPO / 'data' / 'input' / 'datasets'
    ap.add_argument('--pool', default=str(d / 'ahmedberatozer/casmi26-v2-pool/pool_meta.parquet'))
    ap.add_argument('--split', default=str(d / 'dmitriigluzdov/casmi26-fold-safe-fpnet/split.parquet'))
    ap.add_argument('--code', default=str(d / 'ahmedberatozer/casmi26-v4b-models/code'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--limit', type=int, default=0, help='first N candidates only (timing / tests)')
    ap.add_argument('--mass-range', type=float, nargs=2, default=(250.0, 800.0), help='Da; the shortlist keeps vh3_select_h3.MASS_LO..MASS_HI')
    ap.add_argument('--resume', default=None, help='a .partial file of an earlier run over the same candidates: its rows before --start are kept')
    ap.add_argument('--start', type=int, default=0, help='skip the first N candidates (with --resume)')
    ap.add_argument('--np-only', action='store_true', help='source 1 only when nplike (the shortlist drops the others anyway): ~3x fewer candidates')
    a = ap.parse_args()
    pm = pd.read_parquet(a.pool, columns=['key', 'smiles', 'src', 'mass'])
    rows = candidate_rows(pm, pd.read_parquet(a.split), *a.mass_range)
    if a.np_only:
        from vh3_select_h3 import nplike
        rows = np.array([r for r in rows if pm['src'].iat[r] == 3 or nplike(pm['smiles'].iat[r])])
    if a.limit:
        rows = rows[:a.limit]
    kept = []
    if a.resume:
        done = set(int(r) for r in rows[:a.start])
        kept = [x for x in json.load(open(a.resume)) if x['row'] in done]
        rows = rows[a.start:]
    print('candidates', len(rows), flush=True)
    t0, res, slow = time.time(), list(kept), []
    with mp.get_context('fork').Pool(a.workers, initializer=_init, initargs=(a.code, a.pool)) as P:
        for i, (r, par) in enumerate(P.imap_unordered(_work, [int(x) for x in rows], chunksize=4), 1):
            if par is None:
                slow.append(int(r))
            elif par:
                res.append(dict(row=r, key=pm['key'].iat[r], src=int(pm['src'].iat[r]), smiles=pm['smiles'].iat[r], parents=par))
            if i % 2000 == 0:
                Path(a.out + '.partial').write_text(json.dumps(res, separators=(',', ':')))
                print(f'{i}/{len(rows)} with parents {len(res)} {time.time() - t0:.0f}s', flush=True)
    res.sort(key=lambda x: x['row'])
    stats = dict(candidates=int(len(rows)), with_parent=len(res), skipped_slow=len(slow), src3_with_parent=sum(x['src'] == 3 for x in res),
                 seconds=round(time.time() - t0))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(candidates=res, stats=stats, slow_rows=sorted(slow)), separators=(',', ':')))
    print(stats)


if __name__ == '__main__':
    main()
