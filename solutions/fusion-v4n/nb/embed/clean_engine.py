"""Clean v1 engine for C0: casmi Engine + V1FE from ONE fold-safe FPNet checkpoint, restricted families, our res tables.

C0 contract (scratch/c0/CONTRACT.md, points 1-3): the code of ahmedberatozer/casmi26-v4b-models (casmi + fe_v4, MIT) is
used, none of its weights. One checkpoint (dmitriigluzdov/casmi26-fold-safe-fpnet/fpnet_fold0.pt) fills

  * the engine FP bank            casmi.fpnet.ModelBank([fp_ckpt])   (== nb/05 with FP_BANK 'fold0')
  * the three model_views slots   one casmi.fpnet6.ModelBank([fp_ckpt]) whose views are repeated for A, B and D
                                  (== nb/embed/fs_pass.swapped, here permanent: the only pass of C0)

The fe_v4 families are `families` (default model_views, analog_struct, frag2; fragnet and derivation are fitted tables
without training code). `res_dir` replaces code/fe_v4/res for analog_struct / frag2: both read their tables only inside
prepare() from the module global RES, so the global is set after import and before V1FE prepares the families (nothing of
the upstream code is edited). `library_filter(meta) -> meta` removes spectra from the Library before the engine is built
(`meta` = spec_meta with the spectrum index as its index; the kept rows' index selects the spectra).

Every file opened while building is recorded and checked against clean_guard.denied (blocker weights, blocker datasets,
and code/fe_v4/res when res_dir is given): a blocked path raises before it is read.

    E, V, L, P = build(V4CODE, V4MOD, POOL_DIR, 'work', COMP, fp_ckpt, res_dir=RES)
    C, X, F, names, info = V.run(spectra, target)                       # exclude= / drop_pid= reach E.run
Covered by tests/test_clean_engine.py (stub engine; no competition data).
"""
from __future__ import annotations

import builtins
import importlib
import io
import os
import sys
from contextlib import contextmanager
from typing import Callable, List, Optional, Sequence

import numpy as np

FAMILIES_C0 = ('model_views', 'analog_struct', 'frag2')
RES_FAMILIES = ('analog_struct', 'frag2')          # families whose prepare() reads <fe_v4>/res/<family>
POOL_FILES = ('pool_meta.parquet', 'pool_fp.npy', 'pool_frag_off.npy', 'pool_frag_mass.npy', 'fp_bits.npy', 'train_structs.parquet',
              'train_fp_sel.npy')                  # == nb/05_v1_engine.py
N_SLOTS = 3                                        # model_views slots A, B, D


def _denied(path, prefixes):
    import clean_guard
    return clean_guard.denied(path, prefixes)


@contextmanager
def recorded_open(prefixes: Sequence[str] = ()):
    """builtins.open / io.open record every path; a path clean_guard.denied names raises PermissionError before it is read."""
    opened: List[str] = []
    prev = builtins.open

    def g_open(file, *a, **k):
        if not isinstance(file, int):
            r = _denied(file, prefixes)
            if r:
                raise PermissionError(f'clean_engine: {r} must never be opened: {file}')
            opened.append(os.fspath(file) if not isinstance(file, (bytes, str)) else str(file))
        return prev(file, *a, **k)
    builtins.open = g_open; io.open = g_open
    try:
        yield opened
    finally:
        builtins.open = prev; io.open = prev


def link_pool(pool_dir: str, work: str) -> None:
    """Symlink the pool tables into the work folder (== nb/05)."""
    os.makedirs(work, exist_ok=True)
    for f in POOL_FILES:
        dst = os.path.join(work, f)
        if not os.path.lexists(dst):
            os.symlink(os.path.join(pool_dir, f), dst)


def subset_library(L, keep: np.ndarray):
    """The Library L restricted to the spectra `keep` (sorted spectrum indices); fields as Library.__init__ derives them."""
    keep = np.unique(np.asarray(keep, np.int64))
    lens = np.diff(L.off)[keep]
    off = np.zeros(len(keep) + 1, np.int64); np.cumsum(lens, out=off[1:])
    src = np.repeat(L.off[keep] - off[:-1], lens) + np.arange(off[-1], dtype=np.int64)
    L.mz = L.mz[src]; L.it = L.it[src]; L.off = off
    L.meta = L.meta.iloc[keep].reset_index(drop=True)
    L.sid = L.meta.sid.values.astype(np.int64)
    L.lib = L.meta.lib.values.astype(np.int8)
    L.mode = L.meta['mode'].values.astype(np.int8)
    L.instr = L.meta.instr.values.astype(np.int8)
    L.adduct_ix = L.meta.adduct_ix.values.astype(np.int16)
    L.prec = L.meta.precursor_mz.values.astype(np.float64)
    L.n_clean = L.meta.n_clean.values.astype(np.int32)
    L.smass = L.struct_mass[L.sid]
    L.order = np.argsort(L.smass, kind='mergesort')
    L.smass_sorted = L.smass[L.order]
    L._rep = {}
    return L


def repeat_views(V, n: int = N_SLOTS) -> None:
    """V.model_views with ONE bank, its views repeated for the n slots (== fs_pass.swapped's model_views)."""
    base_mv = type(V).model_views

    def model_views(prep):
        zs, es, zm, em, modes = base_mv(V, prep)
        rep = lambda x: np.concatenate([x] * n)
        return rep(zs), rep(es), rep(zm), rep(em), modes
    V.model_views = model_views


def set_res(families: Sequence[str], res_dir: Optional[str]) -> dict:
    """fams.<f>.RES -> <res_dir>/<f> for the res families in `families` (before prepare); returns {family: RES in use}."""
    out = {}
    for f in families:
        if f not in RES_FAMILIES:
            continue
        m = importlib.import_module(f'fams.{f}')
        if res_dir is not None:
            d = os.path.join(res_dir, f)
            assert os.path.isdir(d), f'res_dir has no {f} folder: {d}'
            m.RES = d
        out[f] = m.RES
    return out


def build(v4code: str, v4mod: str, pool_dir: str, work: str, comp_dir: str, fp_ckpt: str,
          families=FAMILIES_C0, res_dir: str | None = None, device: str = 'cpu', library_filter: Optional[Callable] = None):
    """-> (E, V, L, P): casmi Engine with bank=[fp_ckpt], V1FE with model_views slots = fp_ckpt (A,B,D) and only `families`;
    res_dir replaces fe_v4/res for analog_struct/frag2; library_filter(df)->df drops spectra from the Library (leak control
    for training rows). Never touches fe_A/B/D, fpnet_0, ranker_v4b.
    v4mod: the dataset root of casmi26-v4b-models (nothing in it is read here). The work folder gets the pool links and the
    spectrum cache of comp_dir/train.parquet if they are missing (nb/05 makes them before calling)."""
    families = tuple(families)
    fe = os.path.join(v4code, 'fe_v4')
    for p in (fe, v4code):
        if p not in sys.path:
            sys.path.insert(0, p)
    prefixes = [os.path.join(fe, 'res')] if res_dir is not None else []
    with recorded_open(prefixes) as opened:
        link_pool(pool_dir, work)
        if not os.path.exists(os.path.join(work, 'spec_meta.parquet')):
            from casmi.build import build_spec_cache
            build_spec_cache(os.path.join(comp_dir, 'train.parquet'), work)
        from casmi.library import Library
        from casmi.pool import Pool
        from casmi.engine import Engine, EngineCfg
        from casmi import fpnet
        import v1engine
        L = Library(work); P = Pool(work)
        if library_filter is not None:
            meta = L.meta.copy(); meta.index = np.arange(len(meta))
            kept = library_filter(meta)
            subset_library(L, np.asarray(kept.index, np.int64))
        tfp = np.load(os.path.join(work, 'train_fp_sel.npy'))
        bank = fpnet.ModelBank([fp_ckpt], device=device)
        E = Engine(L, P, tfp, EngineCfg(generate=True), bank)
        res_in_use = set_res(families, res_dir)
        V = v1engine.V1FE(E, [fp_ckpt], list(families), device=device)
        repeat_views(V)
    bad = [p for p in opened if _denied(p, prefixes)]
    assert not bad, f'clean_engine: blocker files were opened: {bad}'
    E._clean = dict(fp_ckpt=os.path.abspath(fp_ckpt), families=list(families), res=res_in_use, n_spectra=int(len(L.sid)),
                    opened=sorted(set(os.path.abspath(p) for p in opened)))
    return E, V, L, P
