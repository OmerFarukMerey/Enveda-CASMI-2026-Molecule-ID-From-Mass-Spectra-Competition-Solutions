"""Engine-2 row building for one simulated query molecule: the frozen casmi_engine channels under class-1/class-2 masks, then the runtime feature blocks.

The frozen modules in frozen/ are imported unchanged. The only new logic here is the regime mask:

* the mask is a set of hidden library rows (always rows of the true structure);
* `masked_index` gives the frozen `molecule_channels` an index in which (i) the +-PPM_WIN library rows `crow` exclude
  the hidden rows and (ii) each representative set ('all', 'pos', 'neg') is wrapped in `MaskedReps`;
* `masked_analog_search` (installed as `casmi_engine.analog_search` while rows are built) runs the frozen
  `analog_search` on the full representative set, drops the representative of the true structure when its row is
  hidden and, when the structure still has unhidden rows in that set, adds the representative the frozen `_reps` picks
  from those rows (same sort rule, same cleaning), at the position a rebuilt index would give it.
The truth stays in the candidate pool in every regime, so candidate lists are identical across regimes.

Regimes (`hidden_rows`): 'c2' hides every row of the true structure (class-2); 'c1' hides the structure's rows in the
query library (class-1 as specified in the brief); 'c1q' hides only the query spectra themselves (class-1 variant).
Optional 'c1lib' (`library_reps`, `library_index`): the whole query library hidden, every structure's spectra in it,
as the public rank_train.npz B rows show (negatives lose library hits in class-1 only).

Features are built exactly as `casmi_engine.score_molecules` builds them at run time: `BLOCKS['base']` with the FP
logits for rank_train.npz (31 columns) and base+libx+anapol+fragx with `zlog=None` for sim_rank_rows_nofp.npz (51).

Pool subset (`pool_subset`, `legacy_pool_mask`): an optional mask on the frozen candidate window, used only to build
rows on the pool the public rank_train.npz was built on (training structures U COCONUT, 80-1400 Da).
"""
import os
import sys

import numpy as np
import pandas as pd

FROZEN = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'frozen')
if FROZEN not in sys.path:
    sys.path.insert(0, FROZEN)

import casmi_engine as E  # noqa: E402
import pv  # noqa: E402
from pv import CFG  # noqa: E402

BLOCKS_51 = ('base', 'libx', 'anapol', 'fragx')
FP_COLS = tuple(range(15, 21)) + tuple(range(25, 31))
REP_SETS = ('all', 'pos', 'neg')
REGIMES = ('c1', 'c1q', 'c2')
_FROZEN_ANALOG_SEARCH = E.analog_search
_CACHE = {}


class MaskedReps:
    """Stands in for I['all'|'pos'|'neg'] inside the frozen molecule_channels; read only by masked_analog_search."""

    def __init__(self, name, full, hidden, rebuilt):
        self.name, self.full, self.hidden, self.rebuilt = name, full, hidden, rebuilt


def _qsig(Q):
    return tuple((len(a), float(np.sum(a)), float(np.sum(b))) for a, b in Q)


def masked_analog_search(R, Q, target):
    """Frozen analog_search on the full representative set, then the regime mask (see module docstring)."""
    if not isinstance(R, MaskedReps):
        return _FROZEN_ANALOG_SEARCH(R, Q, target)
    key = (R.name, float(target))
    sig = _qsig(Q)
    if key not in _CACHE:
        full = R.full
        lo = np.searchsorted(full['rep_nm'], target - CFG.ANALOG_WIN, 'left')
        hi = np.searchsorted(full['rep_nm'], target + CFG.ANALOG_WIN, 'right')
        p, s = _FROZEN_ANALOG_SEARCH(full, Q, target)
        _CACHE[key] = (sig, np.asarray(p), np.asarray(s), np.asarray(full['rep'][lo:hi]), np.asarray(full['rep_nm'][lo:hi]))
    sig0, p, s, rows, nm = _CACHE[key]
    if sig0 != sig:
        raise RuntimeError(f'analog cache reused with different query spectra ({R.name})')
    keep = ~np.isin(rows, R.hidden)
    p, s, nm = p[keep], s[keep], nm[keep]
    if R.rebuilt is not None:
        pt, st = _FROZEN_ANALOG_SEARCH(R.rebuilt, Q, target)
        if len(pt):
            nt, ptv = float(R.rebuilt['rep_nm'][0]), int(pt[0])
            at = int(np.sum((nm < nt) | ((nm == nt) & (p < ptv))))
            p = np.insert(p, at, pt[0]).astype(p.dtype)
            s = np.insert(s, at, st[0]).astype(s.dtype)
    return p, s


def install():
    """Route casmi_engine.analog_search through the mask wrapper (a no-op for an unmasked index)."""
    E.analog_search = masked_analog_search


def clear_cache():
    _CACHE.clear()


def hidden_rows(regime, truth_rows, qlib_rows, query_rows):
    """Library rows hidden from the query in a regime (all are rows of the true structure)."""
    if regime == 'c2':
        r = truth_rows
    elif regime == 'c1':
        r = qlib_rows
    elif regime == 'c1q':
        r = query_rows
    else:
        raise ValueError(regime)
    return np.unique(np.asarray(r, np.int64))


def masked_index(L, I, target, truth_p, hidden):
    """Index for molecule_channels with the hidden rows removed (exact for this target: same windows, same order)."""
    tol = target * CFG.PPM_WIN / 1e6
    lo = np.searchsorted(I['lib_nm'], target - tol, 'left')
    hi = np.searchsorted(I['lib_nm'], target + tol, 'right')
    crow = np.asarray(I['lib_rows'][lo:hi])
    keep = ~np.isin(crow, hidden)
    J = dict(lib_rows=crow[keep], lib_nm=np.asarray(I['lib_nm'][lo:hi])[keep])
    rowp = np.asarray(L['row_p'])
    truth_all = np.flatnonzero(rowp == truth_p) if truth_p >= 0 else np.zeros(0, np.int64)
    ok = np.isfinite(np.asarray(L['nm'])[truth_all])
    pol = np.asarray(L['pol'])[truth_all]
    subset = {'all': truth_all[ok], 'pos': truth_all[ok & (pol == 1)], 'neg': truth_all[ok & (pol == -1)]}
    for name in REP_SETS:
        R = I[name]
        idx = np.flatnonzero(np.asarray(R['rep_p']) == truth_p)
        rebuilt = None
        if len(idx) and int(R['rep'][idx[0]]) in set(hidden.tolist()):
            rest = np.setdiff1d(subset[name], hidden)
            if len(rest):
                rebuilt = E._reps(L, rest)
        J[name] = MaskedReps(name, R, hidden, rebuilt)
    return J


def query_target(te):
    """Target neutral mass exactly as compute_channels computes it (median over finite adduct-based masses)."""
    nms = pv.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.astype(str).values)
    nms = nms[np.isfinite(nms)]
    return float(np.median(nms)) if len(nms) else float('nan')


def library_reps(L, keep):
    """Representative sets ('all', 'pos', 'neg') rebuilt by the frozen `_reps` from the index rows where `keep` is true
    (the rows build_index uses: finite neutral mass, structure in the pool), i.e. those of an index built without the
    other rows."""
    nm, rowp = np.asarray(L['nm']), np.asarray(L['row_p'])
    rows = np.where(np.isfinite(nm) & (rowp >= 0) & np.asarray(keep, bool))[0]
    pol = np.asarray(L['pol'])[rows]
    return {'all': E._reps(L, rows), 'pos': E._reps(L, rows[pol == 1]), 'neg': E._reps(L, rows[pol == -1])}


def library_index(I, target, reps, lib_hidden):
    """Index for molecule_channels with every row where `lib_hidden` is true removed: the +-PPM_WIN rows filtered,
    the representative sets replaced by `reps` (library_reps of the remaining rows)."""
    tol = target * CFG.PPM_WIN / 1e6
    lo = np.searchsorted(I['lib_nm'], target - tol, 'left')
    hi = np.searchsorted(I['lib_nm'], target + tol, 'right')
    crow = np.asarray(I['lib_rows'][lo:hi])
    keep = ~np.asarray(lib_hidden)[crow]
    J = dict(lib_rows=crow[keep], lib_nm=np.asarray(I['lib_nm'][lo:hi])[keep])
    J.update({name: reps[name] for name in REP_SETS})
    return J


def molecule_recs(L, I, models, te, truth_p, hidden_by_regime, n_analogs, lib_regimes=None):
    """{(regime, n_analog): rec} from the frozen compute_channels; the analog search runs once per molecule.

    lib_regimes = {regime: (reps, lib_hidden)} adds regimes that hide whole sets of rows (e.g. the query library):
    channels on library_index, i.e. on an index rebuilt without those rows."""
    import pv_fp
    install()
    clear_cache()
    target = query_target(te)
    z = {}
    frozen_logits = pv_fp.molecule_logits

    def memo_logits(*args):
        if 'z' not in z:
            z['z'] = frozen_logits(*args)
        return None if z['z'] is None else z['z'].copy()

    pv_fp.molecule_logits = memo_logits
    n0 = CFG.N_ANALOG
    out = {}
    try:
        for reg, hidden in hidden_by_regime.items():
            J = masked_index(L, I, target, truth_p, hidden)
            for n in n_analogs:
                CFG.N_ANALOG = n
                _, recs = E.compute_channels(L, J, models, te)
                (r,) = recs
                if len(r['cand']) and r['target'] != target:
                    raise RuntimeError('target differs from compute_channels')
                out[(reg, n)] = r
        for reg, (reps, lib_hidden) in (lib_regimes or {}).items():
            J = library_index(I, target, reps, lib_hidden)
            for n in n_analogs:
                CFG.N_ANALOG = n
                _, recs = E.compute_channels(L, J, models, te)
                (r,) = recs
                if len(r['cand']) and r['target'] != target:
                    raise RuntimeError('target differs from compute_channels')
                out[(reg, n)] = r
    finally:
        CFG.N_ANALOG = n0
        pv_fp.molecule_logits = frozen_logits
        clear_cache()
    c0 = next(iter(out.values()))['cand']
    for r in out.values():
        if not np.array_equal(r['cand'], c0):
            raise RuntimeError('candidate lists differ across regimes')
    return out


def rec_features(r, need31, need51):
    """(X31 with FP logits, X51 without) exactly as score_molecules builds them; None where not needed."""
    cfp = E.pool_fps(r['cand'])
    x31 = np.hstack([E.BLOCKS[b](r, cfp) for b in ['base']]).astype(np.float32) if need31 else None
    rr = dict(r, zlog=None)
    x51 = np.hstack([E.BLOCKS[b](rr, cfp) for b in BLOCKS_51]).astype(np.float32) if need51 else None
    return x31, x51


POOL_SUBSETS = ('full', 'legacy')
LEGACY_MASS = (80.0, 1400.0)


def legacy_pool_mask(pool_keys, pool_mass, coco_keys, train_keys):
    """Pool entries the legacy row pool holds: training structures U COCONUT, exact mass 80-1400 Da.

    The rule of the pool the public rank_train.npz candidates came from (`legacy/public_source/build_pool.py`:
    train structures + COCONUT, `good = 80 <= MASS <= 1400`); ChEBI/LMSD and PubChemLite entries are left out.
    """
    keep = set(coco_keys) | set(train_keys)
    inside = np.fromiter((k in keep for k in pool_keys), bool, len(pool_keys))
    m = np.asarray(pool_mass)
    return inside & (m >= LEGACY_MASS[0]) & (m <= LEGACY_MASS[1])


class pool_subset:
    """Context manager: the frozen pool_window returns only the pool indices where `mask` is true (same order).

    compute_channels takes its candidates from pool_window (PPM_WIN, then PPM_FALLBACK when empty), so the candidate
    list becomes the subset of the frozen window; channels, logits and pool indices are untouched. mask=None is a no-op.
    """

    def __init__(self, mask):
        self.mask = None if mask is None else np.asarray(mask, bool)

    def __enter__(self):
        self._frozen = E.pool_window
        if self.mask is not None:
            frozen, mask = self._frozen, self.mask

            def window(t, ppm):
                c = frozen(t, ppm)
                return c[mask[c]]
            E.pool_window = window
        return self

    def __exit__(self, *exc):
        E.pool_window = self._frozen
        return False


def load_fp_models(paths, dev='cpu'):
    """pv_fp.load_fp_models with torch.load(weights_only=True): same checkpoint keys, same name-based grouping."""
    import torch
    import pv_fp
    single, merged, nbits = [], [], None
    for pth in paths:
        ck = torch.load(pth, map_location='cpu', weights_only=True)
        net = pv_fp.FPNet(ck['nbits'], d=ck['d'], layers=ck['layers']).to(dev).eval()
        net.load_state_dict(ck['model'])
        (merged if 'merged' in str(pth).replace('\\', '/').split('/')[-1] else single).append(net)
        nbits = ck['nbits']
    return single, merged, nbits


NULL_CE = 25.0


def query_frame(L, M, rows, mid, null_ce=NULL_CE):
    """A test.parquet-like frame (the columns compute_channels reads) for library rows `rows`.

    A row without collision energy gets [null_ce] (25 eV), the convention of the published FP trainers and logit
    writers (train_fp3.py / score_model.py: CE < 0 or missing -> 25.0). Passed through unchanged, a null CE reaches the
    frozen parse_ce as NaN, the FP logits become NaN and the FP columns degenerate (col 17 NaN, ranks in index order);
    the CE is used for nothing but the FP logits. null_ce=None keeps the null.
    """
    off = L['off']
    recs = []
    for r in rows:
        a, b = int(off[r]), int(off[r + 1])
        if M['ce_null'][r]:
            ce = None if null_ce is None else [float(null_ce)]
        else:
            ce = list(np.asarray(M['ce_val'][M['ce_off'][r]:M['ce_off'][r + 1]], np.float64))
        recs.append(dict(molecule_id=mid,
                         ms2_mzs=np.asarray(L['mz'][a:b], np.float32),
                         ms2_normalized_intensities=np.asarray(L['it'][a:b], np.float32),
                         precursor_mz=float(L['prec'][r]),
                         adduct=M['adduct_names'][M['adduct'][r]] if M['adduct'][r] >= 0 else None,
                         ionization_mode=M['mode_names'][M['mode'][r]] if M['mode'][r] >= 0 else None,
                         collision_energy_ev=ce,
                         instrument_type=M['instr_names'][M['instr'][r]] if M['instr'][r] >= 0 else None))
    return pd.DataFrame(recs)
