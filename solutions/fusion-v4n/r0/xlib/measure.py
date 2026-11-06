"""Offline measurement of the external library against the Enveda timsTOF spectra of train: overlap, true hits, false hits and the promotion threshold.

usage: python solutions/fusion-v4n/r0/xlib/measure.py [--lib data/r0/xlib/xlib.parquet] [--out data/r0/xlib/measure]
           [--max-spec 8] [--workers 10]

The rule (written in README.md "Measurement rule" before any number was computed) is implemented here and nowhere else:
queries are the Enveda timsTOF spectra of train (ingest_lib enveda-np-examples, enveda-180) with a test adduct and a base
peak of at least 1,000 counts (or none given), at most --max-spec per structure in file order; a query molecule is one
metric key. Train is never searched: only the external library is. References of a query spectrum are library spectra of
the same adduct whose structure's neutral mass is within 10 ppm + 1 mDa of the query's neutral mass (precursor minus the
adduct shift). Score = greedy cosine (intensity power 1, m/z power 0, tolerance 0.01 Da) after removing peaks at or
above precursor - 1.6 Da and below 1 % of the remaining base peak, top 50 peaks; n = matched peaks of that pair. Per
query molecule and library structure: best score over all pairs whose n >= k, for each k of K_GRID. The library's
proposal for (t, k) is the structure with the highest such score; it is promoted when that score >= t.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import policy  # noqa: E402

SOL = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(SOL))

QUERY_LIBS = ('enveda-np-examples', 'enveda-180')
MASS_PPM, MASS_DA = 10.0, 0.001
TOL = 0.01
PREC_CUT = 1.6
REL_MIN = 0.01
TOP_PEAKS = 50
K_GRID = (1, 2, 3, 4, 5, 6, 8, 10)
T_GRID = tuple(round(0.50 + 0.01 * i, 2) for i in range(50))     # 0.50 .. 0.99
KEEP_MIN = 0.30                                                  # pairs below this score cannot matter for T_GRID
FPR_MAX = 0.01


def prep(mz, it, prec):
    """Peaks used for scoring: below precursor - PREC_CUT, >= REL_MIN of the remaining base peak, top TOP_PEAKS by intensity."""
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec - PREC_CUT)
    mz, it = mz[ok], it[ok]
    o = np.argsort(mz, kind='stable')
    mz, it = mz[o], it[o]
    if len(it) == 0:
        return mz, it
    it = it / it.max()
    ok = it >= REL_MIN
    mz, it = mz[ok], it[ok]
    if len(it) > TOP_PEAKS:
        o = np.argsort(-it, kind='stable')[:TOP_PEAKS]
        o.sort()
        mz, it = mz[o], it[o]
    return mz, it


def _cosine_py(mz1, it1, mz2, it2, tol=TOL):
    """Greedy cosine (matchms CosineGreedy semantics), reference implementation for the tests."""
    pairs = []
    for i in range(len(mz1)):
        for j in range(len(mz2)):
            if abs(mz1[i] - mz2[j]) <= tol:
                pairs.append((it1[i] * it2[j], i, j))
    pairs.sort(key=lambda x: -x[0])
    u1, u2, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in u1 or j in u2:
            continue
        u1.add(i); u2.add(j); s += p; n += 1
    d = np.sqrt((np.asarray(it1) ** 2).sum() * (np.asarray(it2) ** 2).sum())
    return (s / d if d > 0 else 0.0), n


try:
    import numba

    @numba.njit(cache=True)
    def _cosine_nb(mz1, it1, mz2, it2, tol):
        n1, n2 = mz1.shape[0], mz2.shape[0]
        if n1 == 0 or n2 == 0:
            return 0.0, 0
        cap = n1 * n2
        pv = np.empty(cap); pi = np.empty(cap, np.int64); pj = np.empty(cap, np.int64)
        m = 0
        lo = 0
        for i in range(n1):
            while lo < n2 and mz2[lo] < mz1[i] - tol:
                lo += 1
            j = lo
            while j < n2 and mz2[j] <= mz1[i] + tol:
                pv[m] = it1[i] * it2[j]; pi[m] = i; pj[m] = j; m += 1
                j += 1
        if m == 0:
            return 0.0, 0
        o = np.argsort(-pv[:m], kind='mergesort')
        u1 = np.zeros(n1, np.bool_); u2 = np.zeros(n2, np.bool_)
        s = 0.0; n = 0
        for q in range(m):
            k = o[q]
            if u1[pi[k]] or u2[pj[k]]:
                continue
            u1[pi[k]] = True; u2[pj[k]] = True; s += pv[k]; n += 1
        d = np.sqrt((it1 * it1).sum() * (it2 * it2).sum())
        return (s / d if d > 0 else 0.0), n

    def cosine(mz1, it1, mz2, it2, tol=TOL):
        return _cosine_nb(np.ascontiguousarray(mz1, dtype=np.float64), np.ascontiguousarray(it1, dtype=np.float64),
                          np.ascontiguousarray(mz2, dtype=np.float64), np.ascontiguousarray(it2, dtype=np.float64), tol)
except ImportError:  # pragma: no cover
    cosine = _cosine_py


def instrument_class(itype, instr):
    s = f'{itype or ""} {instr or ""}'.lower()
    if 'tims' in s:
        return 'timsTOF'
    if any(w in s for w in ('orbitrap', 'qft', 'itft', 'q exactive', 'qexactive', 'exploris', 'fusion', 'lumos',
                            'ltq-ft', 'lc-esi-ft', 'hcd', 'id-x', 'velos', 'elite', 'astral')):
        return 'Orbitrap/FT'
    if any(w in s for w in ('tof', 'q-tof', 'qtof', 'zeno', 'tripletof', 'synapt', 'impact', 'maxis', 'compact', 'xevo g2')):
        return 'QTOF'
    if any(w in s for w in ('trap', 'qqq', 'qq', 'triple quad', 'lc-esi-it', 'qit', 'iontrap')):
        return 'ion trap/QqQ'
    return 'other/unknown'


def load_queries(train_path, keys_path, max_spec):
    import pandas as pd
    import pyarrow.parquet as pq
    cols = ['ingest_lib', 'normalized_smiles', 'adduct', 'ionization_mode', 'precursor_mz', 'ms2_mzs',
            'ms2_normalized_intensities', 'base_peak_intensity']
    t = pq.read_table(train_path, columns=cols, filters=[('ingest_lib', 'in', list(QUERY_LIBS))]).to_pandas()
    t['row'] = np.arange(len(t))
    ok = t.adduct.isin(policy.TEST_ADDUCTS) & (t.base_peak_intensity.isna() | (t.base_peak_intensity >= 1000))
    t = t[ok]
    k = pd.read_parquet(keys_path, columns=['normalized_smiles', 'key']).set_index('normalized_smiles').key
    t['key'] = t.normalized_smiles.map(k)
    t = t[t.key.notna()]
    # source of a molecule: the NP panel wins when a key is in both
    src = t.groupby('key').ingest_lib.agg(lambda s: 'enveda-np-examples' if (s == 'enveda-np-examples').any() else 'enveda-180')
    t['mol_source'] = t.key.map(src)
    t = t[t.ingest_lib == t.mol_source]
    t = t.sort_values(['key', 'row'], kind='stable').groupby('key', sort=True).head(max_spec)
    return t.reset_index(drop=True)


def score_pairs(q, lib, mass_index):
    """All (query spectrum, library spectrum) pairs in the window -> arrays (qi, li, score, n); pairs < KEEP_MIN dropped."""
    lm, lmass, ladd, lmz, lit = mass_index
    out_q, out_l, out_s, out_n = [], [], [], []
    for qi in range(len(q)):
        add = q.adduct.iat[qi]
        prec = q.precursor_mz.iat[qi]
        mq = prec - policy.ADDUCT_SHIFT[add]
        tol = mq * MASS_PPM * 1e-6 + MASS_DA
        idx = lm[add]
        if len(idx) == 0:
            continue
        ms = lmass[idx]
        a, b = np.searchsorted(ms, mq - tol), np.searchsorted(ms, mq + tol, side='right')
        if a == b:
            continue
        qmz, qit = q.pmz.iat[qi], q.pit.iat[qi]
        if len(qmz) == 0:
            continue
        for li in idx[a:b]:
            s, n = cosine(qmz, qit, lmz[li], lit[li])
            if s >= KEEP_MIN:
                out_q.append(qi); out_l.append(li); out_s.append(s); out_n.append(n)
    return (np.asarray(out_q, np.int64), np.asarray(out_l, np.int64), np.asarray(out_s), np.asarray(out_n, np.int64))


def best_by_k(qmol, lkey, s, n, nmol):
    """Per (molecule, structure, k): max score over pairs with n >= k. Returns dict k -> DataFrame(mol, key, score)."""
    import pandas as pd
    df = pd.DataFrame(dict(mol=qmol, key=lkey, s=s, n=n))
    out = {}
    for k in K_GRID:
        d = df[df.n >= k]
        out[k] = d.groupby(['mol', 'key'], sort=False).s.max().reset_index()
    return out


def proposals(bk, exclude_truth=None, truth=None, only_new=None):
    """k -> DataFrame(mol, key, score) with the top structure per molecule (optionally excluding the truth / train keys)."""
    out = {}
    for k, d in bk.items():
        if exclude_truth is not None:
            d = d[d.key.values != truth[d.mol.values]]
        if only_new is not None:
            d = d[d.key.isin(only_new)]
        d = d.sort_values(['mol', 's', 'key'], ascending=[True, False, True], kind='stable')
        out[k] = d.groupby('mol', sort=True).head(1).set_index('mol')
    return out


def main(argv=None):
    import pandas as pd
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    data = os.environ.get('CASMI_DATA', os.path.join(REPO, 'data'))
    ap.add_argument('--lib', default=os.path.join(data, 'r0', 'xlib', 'xlib.parquet'))
    ap.add_argument('--keys', default=os.path.join(data, 'r0', 'xlib', 'train_keys.parquet'))
    ap.add_argument('--train', default=None)
    ap.add_argument('--out', default=os.path.join(data, 'r0', 'xlib', 'measure'))
    ap.add_argument('--max-spec', type=int, default=8)
    a = ap.parse_args(argv)
    sys.path.insert(0, HERE)
    import build
    train_path = a.train or build.train_parquet()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    lib = pd.read_parquet(a.lib, columns=['source', 'sublib', 'adduct', 'ionization_mode', 'precursor_mz', 'key',
                                          'neutral_mass', 'in_train', 'ms2_mzs', 'ms2_normalized_intensities',
                                          'instrument_type_given', 'instrument_given'])
    lib['icls'] = [instrument_class(x, y) for x, y in zip(lib.instrument_type_given, lib.instrument_given)]
    P = [prep(m, i, p) for m, i, p in zip(lib.ms2_mzs, lib.ms2_normalized_intensities, lib.precursor_mz)]
    lmz = [p[0] for p in P]; lit = [p[1] for p in P]
    lmass = lib.neutral_mass.to_numpy()
    lm = {}
    for add in policy.TEST_ADDUCTS:
        idx = np.where(lib.adduct.to_numpy() == add)[0]
        lm[add] = idx[np.argsort(lmass[idx], kind='stable')]
    print(f'library {len(lib)} spectra prepared in {time.time() - t0:.0f}s', flush=True)

    tk = pd.read_parquet(a.keys)
    train_keys = set(tk.key.dropna())
    lib_keys = set(lib.key)
    new_keys = lib_keys - train_keys
    # ---------------- item 1: overlap
    libs_of_key = {}
    for k_, ls in zip(tk.key, tk.ingest_libs):
        if k_ is None:
            continue
        libs_of_key.setdefault(k_, set()).update(ls.split(','))
    by_lib = {}
    for k_, ls in libs_of_key.items():
        for l_ in ls:
            by_lib.setdefault(l_, set()).add(k_)
    overlap = {}
    for l_, ks in sorted(by_lib.items()):
        overlap[l_] = dict(train_structures=len(ks), in_xlib=len(ks & lib_keys), share=round(len(ks & lib_keys) / len(ks), 4))
    other = set().union(*[ks for l_, ks in by_lib.items() if l_ not in QUERY_LIBS])
    overlap['_other_train_sources'] = dict(train_structures=len(other), in_xlib=len(other & lib_keys),
                                           share=round(len(other & lib_keys) / len(other), 4))
    only_env = set().union(*[by_lib[l] for l in QUERY_LIBS]) - other
    overlap['_enveda_only_structures'] = dict(train_structures=len(only_env), in_xlib=len(only_env & lib_keys),
                                              share=round(len(only_env & lib_keys) / max(1, len(only_env)), 4))
    new_by_source = {s: int(lib.loc[(lib.source == s) & ~lib.in_train, 'key'].nunique()) for s in sorted(lib.source.unique())}
    new_by_sublib = (lib[~lib.in_train].groupby(['source', 'sublib']).key.nunique().sort_values(ascending=False)
                     .head(40).reset_index().to_dict('records'))
    tims_in_lib = int((lib.icls == 'timsTOF').sum())

    # ---------------- queries
    q = load_queries(train_path, a.keys, a.max_spec)
    PQ = [prep(m, i, p) for m, i, p in zip(q.ms2_mzs, q.ms2_normalized_intensities, q.precursor_mz)]
    q['pmz'] = [p[0] for p in PQ]; q['pit'] = [p[1] for p in PQ]
    mols = q.key.drop_duplicates().tolist()
    mol_ix = {k_: i for i, k_ in enumerate(mols)}
    truth = np.asarray(mols, dtype=object)
    msrc = q.drop_duplicates('key').set_index('key').mol_source.reindex(mols).to_numpy()
    in_lib = np.asarray([k_ in lib_keys for k_ in mols])
    print(f'{len(q)} query spectra, {len(mols)} molecules ({in_lib.sum()} in the library), {time.time() - t0:.0f}s', flush=True)

    qi, li, s, n = score_pairs(q, lib, (lm, lmass, None, lmz, lit))
    print(f'{len(qi)} pairs >= {KEEP_MIN} in {time.time() - t0:.0f}s', flush=True)
    qmol = np.asarray([mol_ix[k_] for k_ in q.key.to_numpy()])[qi]
    lkey = lib.key.to_numpy()[li]
    bk = best_by_k(qmol, lkey, s, n, len(mols))
    prop = proposals(bk)
    prop_loo = proposals(bk, exclude_truth=True, truth=truth)

    def rates(pr, sel, kind):
        """kind 'true': promoted and correct share; 'false': promoted (any) share; 'wrong': promoted and wrong share."""
        res = {}
        ids = np.where(sel)[0]
        N = len(ids)
        for k in K_GRID:
            d = pr[k].reindex(ids)
            sc = d.s.to_numpy(dtype=float)
            ok = d.key.to_numpy() == truth[ids]
            for t in T_GRID:
                pm = np.nan_to_num(sc, nan=-1) >= t
                if kind == 'true':
                    v = (pm & ok).sum()
                elif kind == 'wrong':
                    v = (pm & ~ok).sum()
                else:
                    v = pm.sum()
                res[(k, t)] = (int(v), N)
        return res

    groups = dict(all=np.ones(len(mols), bool), np_panel=msrc == 'enveda-np-examples', enveda180=msrc == 'enveda-180')
    R = {}
    for g, gs in groups.items():
        R[('true', g)] = rates(prop, gs & in_lib, 'true')
        R[('wrong_in_lib', g)] = rates(prop, gs & in_lib, 'wrong')
        R[('false', g)] = rates(prop, gs & ~in_lib, 'false')
        R[('false_loo', g)] = rates(prop_loo, gs & in_lib, 'false')
    # false promotions of a structure outside train only (what a 'new structures only' rule would promote)
    prop_new = proposals(bk, only_new=new_keys)
    for g, gs in groups.items():
        R[('false_newonly', g)] = rates(prop_new, gs & ~in_lib, 'false')
        # in-library molecules: their truth is a train structure, so any promotion of a structure outside train is wrong
        R[('false_newonly_inlib', g)] = rates(prop_new, gs & in_lib, 'false')

    # ---------------- the rule: t*(k) = smallest t with FPR <= 1 % on the not-in-library molecules (all), then best k
    choice = []
    for k in K_GRID:
        ts = [t for t in T_GRID if R[('false', 'all')][(k, t)][0] <= FPR_MAX * R[('false', 'all')][(k, t)][1]]
        if not ts:
            continue
        t = ts[0]
        tv, tn = R[('true', 'all')][(k, t)]
        choice.append(dict(k=k, t=t, true_rate=tv / max(1, tn), fpr=R[('false', 'all')][(k, t)][0] / max(1, R[('false', 'all')][(k, t)][1])))
    best = sorted(choice, key=lambda c: (-c['true_rate'], c['k']))[0] if choice else None
    # secondary (added after a trial on a partial library, see README): the same rule on the leave-own-structure-out set
    choice_loo = []
    for k in K_GRID:
        F = R[('false_loo', 'all')]
        ts = [t for t in T_GRID if F[(k, t)][0] <= FPR_MAX * F[(k, t)][1]]
        if not ts:
            continue
        t = ts[0]
        tv, tn = R[('true', 'all')][(k, t)]
        pv, pn = R[('false_loo', 'np_panel')][(k, t)]
        choice_loo.append(dict(k=k, t=t, true_rate=tv / max(1, tn), fpr_loo=F[(k, t)][0] / max(1, F[(k, t)][1]),
                               fpr_loo_np_panel=pv / max(1, pn),
                               true_rate_np_panel=R[('true', 'np_panel')][(k, t)][0] / max(1, R[('true', 'np_panel')][(k, t)][1])))
    best_loo = sorted(choice_loo, key=lambda c: (-c['true_rate'], c['k']))[0] if choice_loo else None

    def table(kind, g, ks=K_GRID, ts=(0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)):
        rows = []
        for k in ks:
            row = dict(k=k)
            for t in ts:
                v, N = R[(kind, g)][(k, t)]
                row[f't{t:.2f}'] = round(v / max(1, N), 4)
            row['N'] = R[(kind, g)][(k, ts[0])][1]
            rows.append(row)
        return rows

    tables = {f'{kind}:{g}': table(kind, g) for kind in ('true', 'wrong_in_lib', 'false', 'false_loo', 'false_newonly', 'false_newonly_inlib')
              for g in groups}
    at_best = {}
    if best:
        kk, tt = best['k'], best['t']
        for kind in ('true', 'wrong_in_lib', 'false', 'false_loo', 'false_newonly', 'false_newonly_inlib'):
            for g in groups:
                v, N = R[(kind, g)][(kk, tt)]
                at_best[f'{kind}:{g}'] = dict(count=v, n=N, rate=round(v / max(1, N), 4))
    # top-1 without any threshold (k = 1), in-library molecules
    top1 = {}
    for g, gs in groups.items():
        ids = np.where(gs & in_lib)[0]
        d = prop[1].reindex(ids)
        top1[g] = dict(n=len(ids), top1_correct=int((d.key.to_numpy() == truth[ids]).sum()),
                       no_reference_in_window=int(d.s.isna().sum()))

    # ---------------- spectrum-level breakdown (item 2): adduct, mode, reference instrument class
    sp = pd.DataFrame(dict(q=qi, l=li, s=s, n=n))
    sp['lkey'] = lkey
    sp = sp.sort_values(['q', 's', 'lkey'], ascending=[True, False, True], kind='stable').groupby('q').head(1)
    sp['truth'] = q.key.to_numpy()[sp.q]
    sp['adduct'] = q.adduct.to_numpy()[sp.q]
    sp['mode'] = q.ionization_mode.to_numpy()[sp.q]
    sp['icls'] = lib.icls.to_numpy()[sp.l]
    sp['src'] = lib.source.to_numpy()[sp.l]
    sp['in_lib'] = [k_ in lib_keys for k_ in sp.truth]
    sp['ok'] = sp.lkey == sp.truth
    qin = q.key.isin(lib_keys)
    breakdown = {}
    if best:
        kk, tt = best['k'], best['t']
        sp['prom'] = (sp.s >= tt) & (sp.n >= kk)
    else:
        sp['prom'] = False
    qcount = {'adduct': q[qin].groupby('adduct').size(), 'mode': q[qin].groupby('ionization_mode').size()}
    qcount_out = {'adduct': q[~qin].groupby('adduct').size(), 'mode': q[~qin].groupby('ionization_mode').size()}
    for col in ('adduct', 'mode', 'icls', 'src'):
        rows = []
        for key_ in sorted(set(sp[col])):
            d = sp[sp.in_lib & (sp[col] == key_)]
            o = sp[~sp.in_lib & (sp[col] == key_)]
            r = {col: key_, 'in_lib_spectra_with_ref': len(d),
                 'top1_correct_share': round(float(d.ok.mean()), 4) if len(d) else None,
                 'promoted_correct': int((d.prom & d.ok).sum()), 'promoted_wrong': int((d.prom & ~d.ok).sum()),
                 'not_in_lib_spectra_with_ref': len(o), 'not_in_lib_promoted': int(o.prom.sum())}
            if col in qcount:
                r['in_lib_query_spectra'] = int(qcount[col].get(key_, 0))
                r['not_in_lib_query_spectra'] = int(qcount_out[col].get(key_, 0))
            rows.append(r)
        breakdown[col] = rows
    # score x matched-peak bins for in-library spectra: share correct
    sp['sbin'] = pd.cut(sp.s, [0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0001], right=False)
    sp['nbin'] = pd.cut(sp.n, [0, 2, 4, 6, 10, 1000], right=False)
    grid = sp[sp.in_lib].groupby(['sbin', 'nbin'], observed=True).ok.agg(['mean', 'size']).reset_index()
    grid['sbin'] = grid.sbin.astype(str); grid['nbin'] = grid.nbin.astype(str)

    res = dict(rule=dict(mass_ppm=MASS_PPM, mass_da=MASS_DA, tol=TOL, prec_cut=PREC_CUT, rel_min=REL_MIN,
                         top_peaks=TOP_PEAKS, k_grid=K_GRID, t_grid=[T_GRID[0], T_GRID[-1], 0.01], fpr_max=FPR_MAX,
                         max_spec=a.max_spec),
               overlap=overlap, new_structures_by_source=new_by_source, new_structures_total=len(new_keys),
               new_structures_top_sublibs=new_by_sublib, timsTOF_spectra_in_library=tims_in_lib,
               queries=dict(spectra=len(q), molecules=len(mols), in_lib=int(in_lib.sum()),
                            by_source={g: dict(molecules=int(gs.sum()), in_lib=int((gs & in_lib).sum()))
                                       for g, gs in groups.items()}),
               pairs=int(len(qi)), choice_per_k=choice, chosen=best, choice_per_k_loo=choice_loo, chosen_loo=best_loo, at_chosen=at_best, top1_no_threshold=top1,
               tables=tables, breakdown=breakdown, score_peak_grid=grid.to_dict('records'),
               seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, 'MEASURE.json'), 'w') as f:
        json.dump(res, f, indent=1, default=str)
    sp.drop(columns=['sbin', 'nbin']).to_parquet(os.path.join(a.out, 'spectrum_top.parquet'), index=False)
    print(json.dumps(dict(chosen=best, chosen_loo=best_loo, at_chosen=at_best, top1=top1, new=new_by_source), indent=1, default=str))


if __name__ == '__main__':
    main()
