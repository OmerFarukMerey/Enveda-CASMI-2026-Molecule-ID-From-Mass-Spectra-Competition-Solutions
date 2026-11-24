"""vh3: build the extra tier rows that let the virtual tier find an H3 truth (pure numpy/pandas; inlined into the kernel's H3 cell).

An H3 truth T is a pool structure, so the tier (which excludes pool structures) has no row for it. The tier builder's pool-hit side
files `vt_poolhit_{prod,parent,tf}.npy` list every (product row, parent row, transform bit) whose product is a pool structure
(pool_meta row indices). From them we make an EXTRA tier of the layout the runner reads (`h3_mass/off/smiles/npar/tfmask/pc/lp.npy`,
mass-sorted): one row per H3 truth that keeps at least one parent which is not itself held out.
  npar   = number of distinct kept parents        tfmask = OR of 1 << transform bit over the kept (parent, transform) pairs
  pc     = 0 (a class-3 answer is outside PubChem by definition)
  lp     = the tier prior has no value for a pool structure (it was fitted on tier rows); the row gets the mean over its transforms
           of the median prior of the tier's rows made by exactly that transform (strided sample): a route-only stand-in that
           does not reward pool membership. An assumption of the harness, listed in README.md.
"""
from __future__ import annotations

import numpy as np

N_TF = 45


def route_lp_medians(tfmask, lp, n_tf=N_TF, step=16):
    """Median prior of the single-transform rows of each transform, on every `step`-th row of the tier (NaN when no such row)."""
    tf = np.asarray(tfmask[::step]).astype(np.uint64)
    v = np.asarray(lp[::step]).astype(np.float64)
    out = np.full(n_tf, np.nan)
    for t in range(n_tf):
        m = tf == (np.uint64(1) << np.uint64(t))
        if m.any():
            out[t] = float(np.median(v[m]))
    fill = float(np.nanmedian(out)) if np.isfinite(out).any() else 0.0
    return np.where(np.isfinite(out), out, fill)


def build_h3_tier(pool_key, pool_smiles, pool_mass, ph_prod, ph_parent, ph_tf, h3_keys, held_keys, lp_med):
    """-> (arrays, audit). arrays: mass f8, off i8 (n + 1), smiles u1, npar u2, tfmask u8, pc u1, lp f2, parent i4, pool_row i4."""
    pool_key = np.asarray(pool_key)
    prod, par, tf = np.asarray(ph_prod, np.int64), np.asarray(ph_parent, np.int64), np.asarray(ph_tf, np.int64)
    assert prod.shape == par.shape == tf.shape and (tf >= 0).all() and (tf < N_TF).all()
    h3_rows = np.flatnonzero(np.isin(pool_key, np.asarray(sorted(h3_keys))))
    row_key = {int(r): str(pool_key[r]) for r in h3_rows}
    held_row = np.isin(pool_key, np.asarray(sorted(held_keys)))
    keep = np.isin(prod, h3_rows) & ~held_row[par] & (par != prod)
    parents, masks = {}, {}
    for p, q, t in zip(prod[keep].tolist(), par[keep].tolist(), tf[keep].tolist()):
        parents.setdefault(p, set()).add(q)
        masks[p] = masks.get(p, 0) | (1 << t)
    all_hits = set(prod[np.isin(prod, h3_rows)].tolist())
    rows = sorted(parents, key=lambda r: (float(pool_mass[r]), r))
    smi = [str(pool_smiles[r]).encode('ascii') for r in rows]
    off = np.zeros(len(rows) + 1, np.int64)
    off[1:] = np.cumsum([len(x) for x in smi])
    lp_med = np.asarray(lp_med, np.float64)
    lp = np.array([np.mean([lp_med[t] for t in range(N_TF) if masks[r] >> t & 1]) for r in rows], np.float16)
    arrays = dict(mass=np.array([pool_mass[r] for r in rows], np.float64), off=off, smiles=np.frombuffer(b''.join(smi), np.uint8),
                  npar=np.array([len(parents[r]) for r in rows], np.uint16), tfmask=np.array([masks[r] for r in rows], np.uint64),
                  pc=np.zeros(len(rows), np.uint8), lp=lp, parent=np.array([min(parents[r]) for r in rows], np.int32),
                  pool_row=np.array(rows, np.int32))
    audit = dict(h3_keys=len(h3_keys), h3_keys_in_pool=int(len(h3_rows)), rows=len(rows),
                 keys_without_poolhit=sorted(row_key[r] for r in row_key if r not in all_hits),
                 keys_only_held_parents=sorted(row_key[r] for r in row_key if r in all_hits and r not in parents),
                 npar_mean=round(float(arrays['npar'].mean()), 3) if rows else None)
    return arrays, audit


def write_h3_tier(directory, arrays):
    """Write the arrays as h3_<name>.npy (the runner reads <prefix>mass.npy, off, smiles, pc, npar, tfmask and the prior file)."""
    from pathlib import Path
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    for k, v in arrays.items():
        np.save(d / f'h3_{k}.npy', v)
    return d / 'h3_mass.npy', d / 'h3_lp.npy'
