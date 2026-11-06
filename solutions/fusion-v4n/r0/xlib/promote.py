"""External-library promotion step (switch xlib_promote): a library structure outside the run's train goes to rank 1 when its spectral match clears the threshold and the chain's own library match is below its gate.

build_r0.py pastes this file into a new outer cell after the final list (base cell 15) when xlib_promote is strict or
primary; replay.py and the tests import it. Standard library, numpy and pandas; RDKit (the metric's 2026.03.3, installed
by the notebook's stage 0) only for the metric key of list entries that might already hold the proposal.

The rule is the decision of solutions/fusion-v4n/EXPERIMENTS.md, 2026-11-06, "Decision on the external library", and
the search is r0/xlib/measure.py's rule, unchanged:
  outside train  library structures whose metric key is not the key of any normalized_smiles of the run's train copy
                 (the copy the chain builds its libraries from; train_keys.parquet maps normalized_smiles -> metric key,
                 a SMILES missing from it is keyed here with the metric's own function)
  references     library spectra of those structures with the query's adduct whose structure neutral mass is within
                 10 ppm + 1 mDa of the query's (precursor minus the adduct shift)
  score          greedy cosine (intensity power 1, m/z power 0, 0.01 Da) on peaks below precursor - 1.6 Da that are at
                 least 1 % of the remaining base peak, top 50; n = matched peaks of the pair (library peaks are cleaned
                 the same way when the compact library is built)
  proposal       per molecule (all its spectra) and structure: best score over the pairs with n >= k; the structure
                 with the highest such score (ties: smaller key)
  promotion      score >= t AND the chain's train-library match of the molecule (LIB_MAX, the per-molecule maximum of
                 library_max in neural_candidate_features.parquet; 0 when absent, as the chain's own gate reads it) is
                 below the chain's gate 0.87. The proposal moves to rank 1: moved if a list entry has its metric key,
                 else inserted (its SMILES from the library) with rank 26 dropped. Nothing else in the list changes.
  thresholds     strict = (0.96, 8), primary = (0.87, 6)
"""
import json
import os
import time

XLIB_THRESHOLDS = {'strict': (0.96, 8), 'primary': (0.87, 6)}
XLIB_CHAIN_GATE = 0.87
XLIB_DEPTH = 25
XLIB_MASS_PPM, XLIB_MASS_DA = 10.0, 0.001
XLIB_TOL = 0.01
XLIB_PREC_CUT = 1.6
XLIB_REL_MIN = 0.01
XLIB_TOP_PEAKS = 50
_XP = 1.007276467
_XE = 0.000548580
_XH2O = 18.010564684
# m/z = M + shift (charge 1), as r0/xlib/policy.py ADDUCT_SHIFT
XLIB_ADDUCT_SHIFT = {
    '[M+H]+': _XP, '[M+NH4]+': 18.034374120 - _XE, '[M-H2O+H]+': _XP - _XH2O, '[M-2H2O+H]+': _XP - 2 * _XH2O,
    '[M+Na]+': 22.989769282 - _XE, '[M+K]+': 38.963706486 - _XE, '[M-H]-': -_XP, '[M-H2O-H]-': -_XP - _XH2O,
    '[M+CH2O2-H]-': 46.005479308 - _XP, '[M+Cl]-': 34.968852682 + _XE,
}


def xlib_prep(mz, it, prec):
    """Peaks used for scoring (measure.prep): below prec - 1.6 Da, >= 1 % of the remaining base peak, top 50 by intensity."""
    import numpy as np
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0) & (mz < prec - XLIB_PREC_CUT)
    mz, it = mz[ok], it[ok]
    o = np.argsort(mz, kind='stable')
    mz, it = mz[o], it[o]
    if len(it) == 0:
        return mz, it
    it = it / it.max()
    ok = it >= XLIB_REL_MIN
    mz, it = mz[ok], it[ok]
    if len(it) > XLIB_TOP_PEAKS:
        o = np.argsort(-it, kind='stable')[:XLIB_TOP_PEAKS]
        o.sort()
        mz, it = mz[o], it[o]
    return mz, it


def xlib_cosine(mz1, it1, mz2, it2, tol=XLIB_TOL):
    """Greedy cosine (measure.py semantics: candidate pairs in (i, j) order, stable sort by product, greedy); (score, n)."""
    import numpy as np
    mz1 = np.asarray(mz1, dtype=np.float64); it1 = np.asarray(it1, dtype=np.float64)
    mz2 = np.asarray(mz2, dtype=np.float64); it2 = np.asarray(it2, dtype=np.float64)
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0, 0
    # measure.py's window test: mz2 >= mz1 - tol and mz2 <= mz1 + tol
    ok = (mz2[None, :] >= mz1[:, None] - tol) & (mz2[None, :] <= mz1[:, None] + tol)
    pi, pj = np.nonzero(ok)
    if len(pi) == 0:
        return 0.0, 0
    pv = it1[pi] * it2[pj]
    o = np.argsort(-pv, kind='mergesort')
    u1 = np.zeros(len(mz1), bool); u2 = np.zeros(len(mz2), bool)
    s, n = 0.0, 0
    for q in o:
        i, j = pi[q], pj[q]
        if u1[i] or u2[j]:
            continue
        u1[i] = True; u2[j] = True; s += pv[q]; n += 1
    d = np.sqrt((it1 * it1).sum() * (it2 * it2).sum())
    return (s / d if d > 0 else 0.0), n


def xlib_train_keys(train_smiles, smiles_key, key_fn):
    """Metric keys of the run's train copy: normalized_smiles -> key from the shipped table, key_fn for the rest.
    Returns (set of keys, number of SMILES keyed with key_fn)."""
    keys, unknown = set(), 0
    for s in set(train_smiles):
        k = smiles_key.get(s)
        if k is None:
            unknown += 1
            k = key_fn(s)
        if k:
            keys.add(k)
    return keys, unknown


def xlib_index(lib):
    """lib: DataFrame (key, adduct, neutral_mass, mz, intensity, ...) of the searchable references ->
    {adduct: (row positions sorted by neutral_mass, their masses)}."""
    import numpy as np
    out = {}
    mass = lib['neutral_mass'].to_numpy(dtype=np.float64)
    add = lib['adduct'].to_numpy()
    for a in sorted(set(add)):
        idx = np.where(add == a)[0]
        idx = idx[np.argsort(mass[idx], kind='stable')]
        out[a] = (idx, mass[idx])
    return out


def xlib_search(queries, lib, k):
    """queries: DataFrame (molecule_id, adduct, precursor_mz, ms2_mzs, ms2_normalized_intensities), one row per test
    spectrum; lib: references (key, adduct, neutral_mass, mz, intensity; peaks already cleaned with xlib_prep).
    Returns {molecule_id: dict(key, score, n, row)}: the proposal (best structure over pairs with n >= k) and its best
    pair (row = position in lib; ties on the score: smaller row)."""
    import numpy as np
    index = xlib_index(lib)
    lkey = lib['key'].to_numpy()
    lmz = lib['mz'].to_numpy()
    lit = lib['intensity'].to_numpy()
    best = {}                                             # (mid, key) -> (score, n, row)
    for mid, add, prec, mz, it in zip(queries['molecule_id'], queries['adduct'], queries['precursor_mz'],
                                      queries['ms2_mzs'], queries['ms2_normalized_intensities']):
        if add not in XLIB_ADDUCT_SHIFT or add not in index or prec is None or not np.isfinite(prec):
            continue
        mq = float(prec) - XLIB_ADDUCT_SHIFT[add]
        tol = mq * XLIB_MASS_PPM * 1e-6 + XLIB_MASS_DA
        idx, ms = index[add]
        a, b = np.searchsorted(ms, mq - tol), np.searchsorted(ms, mq + tol, side='right')
        if a == b:
            continue
        qmz, qit = xlib_prep(mz, it, float(prec))
        if len(qmz) == 0:
            continue
        for li in idx[a:b]:
            s, n = xlib_cosine(qmz, qit, lmz[li], lit[li])
            if n < k:
                continue
            kk = (str(mid), lkey[li])
            old = best.get(kk)
            if old is None or s > old[0] or (s == old[0] and li < old[2]):
                best[kk] = (float(s), int(n), int(li))
    out = {}
    for (mid, key), (s, n, li) in best.items():
        cur = out.get(mid)
        if cur is None or s > cur['score'] or (s == cur['score'] and key < cur['key']):
            out[mid] = dict(key=key, score=s, n=n, row=li)
    return out


def xlib_promote(lists, proposals, lib_max, t, gate, key_fn, smiles_of_key, depth=XLIB_DEPTH):
    """lists {mid: [smiles]}; proposals from xlib_search; lib_max {mid: chain's library match}. Returns (new lists,
    records): one record per molecule where the rule fires (score >= t and lib < gate), with what was done."""
    new, recs = {}, []
    for mid, lst in lists.items():
        lst = list(lst)
        p = proposals.get(mid)
        lib = lib_max.get(mid)
        libv = float(lib) if lib is not None else 0.0
        if p is None or not p['score'] >= t or not libv < gate:
            new[mid] = lst
            continue
        keys = [key_fn(s) for s in lst]
        if p['key'] in keys:
            r = keys.index(p['key'])
            action = 'already_rank1' if r == 0 else f'moved_from_rank_{r + 1}'
            out = [lst[r]] + lst[:r] + lst[r + 1:]
            dropped = None
        else:
            out = [smiles_of_key[p['key']]] + lst
            dropped = out[depth] if len(out) > depth else None
            out = out[:depth]
            action = 'inserted'
        new[mid] = out
        recs.append(dict(molecule_id=mid, key=p['key'], smiles=out[0], score=round(p['score'], 6), n=p['n'],
                         lib=(None if lib is None else round(libv, 6)), action=action, dropped=dropped, row=p['row']))
    return new, recs


def xlib_metric_key_fn():
    """The metric's key (tautomer-canonical InChIKey14, RDKit), cached; None when RDKit cannot parse."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog('rdApp.*')
    taut = rdMolStandardize.TautomerEnumerator()
    cache = {}

    def key(s):
        if s not in cache:
            k = None
            try:
                m = Chem.MolFromSmiles(str(s))
                if m is not None:
                    k = Chem.MolToInchiKey(taut.Canonicalize(m))[:14] or None
            except Exception:
                k = None
            cache[s] = k
        return cache[s]
    return key


def xlib_load(lib_path, keys_path, train_path, key_fn):
    """(references outside the run's train, smiles_of_key, info): the compact library filtered to structures whose
    metric key is not a key of the train copy at train_path."""
    import pandas as pd
    import pyarrow.parquet as pq
    tk = pd.read_parquet(keys_path, columns=['normalized_smiles', 'key'])
    smiles_key = dict(zip(tk.normalized_smiles, tk.key))
    train_smiles = pq.read_table(train_path, columns=['normalized_smiles']).column(0).unique().to_pylist()
    train_keys, unknown = xlib_train_keys(train_smiles, smiles_key, key_fn)
    meta = pd.read_parquet(lib_path, columns=['key'])
    out = ~meta.key.isin(train_keys).to_numpy()
    lib = pq.read_table(lib_path).take(pd.Series(out).to_numpy().nonzero()[0]).to_pandas()
    lib = lib.reset_index(drop=True)
    smiles_of_key = dict(zip(lib.key, lib.smiles))
    info = dict(library_spectra=int(len(meta)), library_structures=int(meta.key.nunique()),
                train_smiles=len(train_smiles), train_smiles_keyed_here=unknown, train_keys=len(train_keys),
                outside_spectra=int(len(lib)), outside_structures=int(lib.key.nunique()))
    return lib, smiles_of_key, info


def xlib_cell(root, comp, input_root, lib_max, sample_ids, mode, gate):
    """The notebook step: reads submission.csv, rewrites it with the promotions, writes xlib_promotions.json. Returns
    the report. Raises on any problem before submission.csv is replaced (the caller keeps the list as it was)."""
    import glob
    import pandas as pd
    t0 = time.time()
    t, k = XLIB_THRESHOLDS[mode]

    def find(pattern):
        hits = sorted(glob.glob(os.path.join(str(input_root), '**', pattern), recursive=True), key=len)
        if not hits:
            raise FileNotFoundError(pattern)
        return hits[0]
    lib_path = find('casmi26-r0-xlib/xlib/xlib_compact.parquet')
    keys_path = find('casmi26-r0-xlib/xlib/train_keys.parquet')
    key_fn = xlib_metric_key_fn()
    lib, smiles_of_key, info = xlib_load(lib_path, keys_path, os.path.join(str(comp), 'train.parquet'), key_fn)
    q = pd.read_parquet(os.path.join(str(comp), 'test.parquet'),
                        columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    q['molecule_id'] = q.molecule_id.astype(str)
    props = xlib_search(q, lib, k)
    sub_path = os.path.join(str(root), 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'] and sub.molecule_id.tolist() == list(sample_ids)
    lists = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    lm = {str(m): float(v) for m, v in (lib_max or {}).items()}
    new, recs = xlib_promote(lists, props, lm, t, gate, key_fn, smiles_of_key)
    for r in recs:
        row = lib.iloc[r.pop('row')]
        r.update(source=row['source'], record_id=row['record_id'], licence=row['licence'])
    out = pd.DataFrame({'molecule_id': sub.molecule_id, 'smiles': [';'.join(new[m]) for m in sub.molecule_id]})
    assert out.smiles.str.split(';').map(len).between(1, XLIB_DEPTH).all()
    assert out.smiles.str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
    changed = int(sum(a != b for a, b in zip(out.smiles, sub.smiles)))
    rep = dict(status='applied', mode=mode, threshold=t, min_peaks=k, gate=gate, lib_max_molecules=len(lm), **info,
               molecules=len(sub), molecules_with_proposal=len(props),
               proposals_above_threshold=int(sum(p['score'] >= t for p in props.values())),
               promotions=len(recs), lists_changed=changed,
               inserted=sum(r['action'] == 'inserted' for r in recs),
               moved=sum(r['action'].startswith('moved') for r in recs),
               already_rank1=sum(r['action'] == 'already_rank1' for r in recs),
               seconds=round(time.time() - t0, 1), library=lib_path, records=recs)
    tmp = sub_path + '.xlib.tmp'
    out.to_csv(tmp, index=False)
    with open(os.path.join(str(root), 'xlib_promotions.json'), 'w') as f:
        json.dump(rep, f, indent=1, default=str)
    os.replace(tmp, sub_path)
    return rep
