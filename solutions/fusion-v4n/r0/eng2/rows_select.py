"""Query selection of the rows driver: which structures, which query library and which spectra each simulated molecule uses.

Sets (seeded, deterministic given the engine cache, the split and the seed):
* A    = every enveda-np-examples structure (the published split's forced part); query = its np-examples spectra, first 8
         in train row order.
* B    = 569 structures from the published VAL extra part (VAL minus A), in the order of default_rng(seed).permutation
         of the sorted keys; query = the published B writer's rule (hard_logits_*.py): the library of the structure's
         first train row, its first 5 spectra there.
* EVAL = the next 600 structures of the same permutation (disjoint from A, B and every #22 molecule); B's query rule.
* #22  = megayak's set sizes: np 250 (= the A molecules), gnps 400, riken 300, mona 300, msdial 300, massbank 300,
         pluskal_ms2 400. Per set: structures with spectra in that library, minus EVAL and minus structures already used
         by an earlier #22 set, in the order of default_rng([seed, set index]).permutation; query = the structure's first
         5 spectra in that library.
A structure is accepted only when its query gives a finite target and the true structure is in the candidate window
(casmi_engine.pool_window at PPM_WIN, PPM_FALLBACK when empty), as every public row group has its truth.
"""
import numpy as np
import pandas as pd

from rows_engine import E, pv, CFG

SETS22 = (('np', 'enveda-np-examples', 250), ('gnps', 'gnps', 400), ('riken', 'riken', 300), ('mona', 'mona', 300),
          ('msdial', 'msdial', 300), ('massbank', 'massbank', 300), ('pluskal_ms2', 'pluskal_ms2', 400))
N_B, N_EVAL = 569, 600
CAP_A, CAP = 8, 5


def _k2i(keys):
    s = pd.Series(np.arange(len(keys)), index=keys)
    return s[~s.index.duplicated()]


class Selector:
    def __init__(self, L, M, POOL, ik):
        self.L, self.M, self.POOL = L, M, POOL
        self.lib_names = M['lib_names']
        self.libcode = np.asarray(M['lib'])
        self.rows_of = pd.Series(np.arange(len(ik))).groupby(pd.Series(ik, dtype=object)).indices
        self.k2i = _k2i(POOL['keys'])
        E.POOL = POOL

    def lib_rows(self, key, lib):
        r = self.rows_of.get(key, np.zeros(0, np.int64))
        return r[self.libcode[r] == self.lib_names.index(lib)] if lib in self.lib_names else r[:0]

    def molecule(self, key, rule, lib=None):
        """Query definition for `key`, or None when it cannot give a row group with its truth."""
        allr = np.sort(self.rows_of.get(key, np.zeros(0, np.int64)))
        if not len(allr):
            return None
        if rule == 'first5':
            lib = self.lib_names[self.libcode[allr[0]]]
        cap = CAP_A if rule == 'np8' else CAP
        qlib_rows = np.sort(self.lib_rows(key, lib))
        q = qlib_rows[:cap]
        if not len(q):
            return None
        add = np.array([self.M['adduct_names'][c] if c >= 0 else None for c in self.M['adduct'][q]], dtype=object)
        nms = pv.neutral_mass(np.asarray(self.L['prec'])[q].astype(np.float64), add.astype(str))
        nms = nms[np.isfinite(nms)]
        if not len(nms):
            return None
        target = float(np.median(nms))
        tp = int(self.k2i.get(key, -1))
        if tp < 0:
            return None
        cand = E.pool_window(target, CFG.PPM_WIN)
        if len(cand) == 0:
            cand = E.pool_window(target, CFG.PPM_FALLBACK)
        if tp not in set(cand.tolist()):
            return None
        return dict(key=key, qlib=lib, rule=rule, rows=q.tolist(), qlib_rows=qlib_rows.tolist(), truth_rows=allr.tolist(),
                    truth_p=tp, target=target, n_cand=int(len(cand)))

    def take(self, keys, n, rule, lib=None, exclude=()):
        """First n acceptable molecules of `keys` in order: (molecules, rejected count, index after the last one taken)."""
        out, rejected, i = [], 0, 0
        ex = set(exclude)
        keys = list(keys)
        while i < len(keys) and len(out) < n:
            k = keys[i]
            i += 1
            if k in ex:
                continue
            m = self.molecule(k, rule, lib)
            if m is None:
                rejected += 1
                continue
            out.append(m)
        return out, rejected, i


def select(sel, forced, val_extra, seed):
    """{'A': [...], 'B': [...], 'EVAL': [...], 'S22': {set: [...]}, 'report': {...}}."""
    rep = {}
    A, rej, _ = sel.take(sorted(forced), len(forced), 'np8', 'enveda-np-examples')
    rep['A'] = dict(n=len(A), rejected=rej, wanted=len(forced))
    extra = sorted(set(val_extra) - set(forced))
    perm = list(np.random.default_rng(seed).permutation(np.array(extra, dtype=object)))
    B, rej_b, nxt = sel.take(perm, N_B, 'first5')
    EV, rej_e, _ = sel.take(perm[nxt:], N_EVAL, 'first5')
    rep['B'] = dict(n=len(B), rejected=rej_b)
    rep['EVAL'] = dict(n=len(EV), rejected=rej_e)
    ev = {m['key'] for m in EV}
    S22 = {'np': A}
    used22 = {m['key'] for m in A}
    for si, (name, lib, n) in enumerate(SETS22):
        if name == 'np':
            continue
        code = sel.lib_names.index(lib)
        keys = sorted({k for k, r in sel.rows_of.items() if np.any(sel.libcode[r] == code)})
        perm22 = np.random.default_rng([seed, si]).permutation(np.array(keys, dtype=object))
        S22[name], rej, _ = sel.take(perm22, n, 'lib5', lib, exclude=ev | used22)
        used22 |= {m['key'] for m in S22[name]}
        rep[name] = dict(n=len(S22[name]), rejected=rej, pool=len(keys))
    allk = [m['key'] for m in A + B] + [m['key'] for s in S22.values() for m in s]
    if ev & set(allk):
        raise RuntimeError('evaluation structures leak into a row file')
    return dict(A=A, B=B, EVAL=EV, S22=S22, report=rep)
