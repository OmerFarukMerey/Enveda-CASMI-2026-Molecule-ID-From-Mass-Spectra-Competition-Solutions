"""In-train external-library overlay (switch xlib_promote=overlay): the best library structure goes to rank 1 when a test spectrum matches one of its reference spectra at sqrt-intensity cosine >= 0.80 with >= 4 peaks and the chain's own library match is below 0.90, whether or not the structure is in train.

Our implementation, on our own library (r0/xlib/build.py, raw peaks shipped as xlib_raw.parquet by r0/xlib/raw.py), of
the rule the public fork line runs as its "APEX overlay" cell (analyticaobscura/casmi-2026, alexchilton's 0.487 and 0.492
notebooks; thresholds from alexchilton's one-knob arms: TAU 0.85 -> 0.80 was +0.006 on the public board, 0.80 -> 0.75,
K_PEAKS 4 -> 3 and LIB_TAU 0.90 -> 0.95 were flat, and Hemre's ax13t showed that limiting it to structures outside train
loses the whole gain). No code is copied; the semantics are matched so the thresholds keep their meaning:
  query peaks     m/z > 0, intensity > 0, m/z <= precursor + 0.5 (the precursor peak stays), sorted by m/z
  reference peaks the record's raw peaks with m/z > 0, intensity > 0; records with fewer than 3 are skipped
  references      every GNPS and MassBank spectrum of the library (OVERLAY_SOURCES; the fork has no MSnLib) of the
                  query's ion mode whose precursor m/z is within 10 ppm + 0.002 Da of the query's (any adduct label, as
                  the fork's search)
  score           greedy cosine on square-root intensities, each spectrum scaled to unit length, peak pairs within
                  0.015 Da taken by descending product (ties: larger query index, then larger reference index), each
                  peak used once; n = matched pairs
  proposal        per molecule over all its test spectra: the first reference, in query order and then precursor
                  order, with the highest score among those with n >= 4
  promotion       score >= 0.80 AND the chain's library match (LIB_MAX, the per-molecule maximum of library_max the
                  MIDX layer's gate reads; equal per molecule to the fork's frozen_candidate_evidence library_max on both
                  R0a validation runs) below 0.90: promote.xlib_promote moves the proposal to rank 1 by metric key, or
                  inserts it with rank 26 dropped (the fork compares SMILES strings and can leave a second copy below).
build_r0.py pastes promote.py and this file into the step's cell (strict and primary paste promote.py alone, so their
cells are unchanged); r0/xlib/replay.py --rule overlay and the tests import both.
"""
import json
import os
import time

OVERLAY_T = 0.80
OVERLAY_K = 4
OVERLAY_GATE = 0.90
OVERLAY_TOL = 0.015
OVERLAY_PPM, OVERLAY_DA = 10.0, 0.002
OVERLAY_PREC_SLACK = 0.5
OVERLAY_MIN_REF_PEAKS = 3
# The fork's references are GNPS, MassBank and MoNA; ours are GNPS, MassBank and MSnLib. MSnLib (387,054 of our 593,041
# spectra, mostly isomer-rich screening libraries) is left out so the rule runs on the kind of library its thresholds were
# set on. Chosen after the replay (EXPERIMENTS.md, 2026-11-16): with MSnLib every loss on kept answers and on answers in
# no library came from it.
OVERLAY_SOURCES = ('gnps', 'massbank')


def overlay_query_peaks(mz, it, prec):
    """Query peaks as the rule reads them: m/z > 0, intensity > 0, m/z <= precursor + 0.5, sorted by m/z."""
    import numpy as np
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0) & (mz <= float(prec) + OVERLAY_PREC_SLACK)
    mz, it = mz[ok], it[ok]
    o = np.argsort(mz, kind='stable')
    return mz[o], it[o]


def overlay_unit_sqrt(it):
    """Square-root intensities scaled to unit length (the cosine's weights)."""
    import numpy as np
    a = np.sqrt(np.asarray(it, dtype=np.float64))
    return a / (np.linalg.norm(a) + 1e-12)


def overlay_cosine(qm, qa, rm, ra, tol=OVERLAY_TOL):
    """Greedy cosine of two peak lists with unit-length sqrt weights qa, ra (m/z sorted); (score, n)."""
    import numpy as np
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    j0 = np.searchsorted(rm, qm - tol, 'left')
    j1 = np.searchsorted(rm, qm + tol, 'right')
    cnt = j1 - j0
    if cnt.sum() == 0:
        return 0.0, 0
    pi = np.repeat(np.arange(len(qm)), cnt)
    pj = np.concatenate([np.arange(a, b) for a, b in zip(j0, j1) if b > a])
    pv = qa[pi] * ra[pj]
    o = np.lexsort((-pj, -pi, -pv))          # descending product, then larger i, then larger j
    u1 = np.zeros(len(qm), bool); u2 = np.zeros(len(rm), bool)
    s, n = 0.0, 0
    for q in o:
        i, j = pi[q], pj[q]
        if u1[i] or u2[j]:
            continue
        u1[i] = True; u2[j] = True; s += float(pv[q]); n += 1
    return s, n


def overlay_mode(v):
    """+1 for a positive ion mode, -1 otherwise (the fork's 'pos' test)."""
    return 1 if 'pos' in str(v).lower() else -1


def overlay_refs(lib):
    """lib: DataFrame (key, ionization_mode, precursor_mz, mz, intensity, ...) -> the searchable references: records with
    >= 3 usable peaks, in stable precursor order, with m/z sorted and unit sqrt weights precomputed."""
    import numpy as np
    keep, mzs, was = [], [], []
    for r, (mz, it) in enumerate(zip(lib['mz'], lib['intensity'])):
        mz = np.asarray(mz, dtype=np.float64); it = np.asarray(it, dtype=np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
        mz, it = mz[ok], it[ok]
        if len(mz) < OVERLAY_MIN_REF_PEAKS:
            continue
        o = np.argsort(mz, kind='stable')
        keep.append(r); mzs.append(mz[o]); was.append(overlay_unit_sqrt(it[o]))
    keep = np.asarray(keep, dtype=np.int64)
    prec = lib['precursor_mz'].to_numpy(dtype=np.float64)[keep]
    mode = np.asarray([overlay_mode(v) for v in lib['ionization_mode'].to_numpy()[keep]], dtype=np.int8)
    o = np.argsort(prec, kind='stable')
    return dict(row=keep[o], prec=prec[o], mode=mode[o], mz=[mzs[i] for i in o], wa=[was[i] for i in o],
                key=lib['key'].to_numpy()[keep[o]])


def overlay_search(queries, refs, k=OVERLAY_K):
    """queries: DataFrame (molecule_id, ionization_mode, precursor_mz, ms2_mzs, ms2_normalized_intensities), one row per
    test spectrum, in test order; refs from overlay_refs. Returns {molecule_id: dict(key, score, n, row)} (row = the
    reference's position in the library frame)."""
    import numpy as np
    out = {}
    prec_a = refs['prec']
    for mid, im, prec, mz, it in zip(queries['molecule_id'], queries['ionization_mode'], queries['precursor_mz'],
                                     queries['ms2_mzs'], queries['ms2_normalized_intensities']):
        if prec is None or not np.isfinite(prec):
            continue
        prec = float(prec)
        qm, qi = overlay_query_peaks(mz, it, prec)
        if len(qm) == 0:
            continue
        qa = overlay_unit_sqrt(qi)
        qmode = overlay_mode(im)
        tol = prec * OVERLAY_PPM * 1e-6 + OVERLAY_DA
        a, b = np.searchsorted(prec_a, prec - tol, 'left'), np.searchsorted(prec_a, prec + tol, 'right')
        mid = str(mid)
        for ri in range(a, b):
            if refs['mode'][ri] != qmode:
                continue
            s, n = overlay_cosine(qm, qa, refs['mz'][ri], refs['wa'][ri])
            cur = out.get(mid)
            if n >= k and (cur is None or s > cur['score']):
                out[mid] = dict(key=refs['key'][ri], score=float(s), n=int(n), row=int(refs['row'][ri]))
    return out


def overlay_load(raw_path, sources=OVERLAY_SOURCES):
    """(library frame, references, smiles_of_key, info) from xlib_raw.parquet: every structure, train or not, of the
    spectra whose source is in `sources` (None: all)."""
    import pandas as pd
    lib = pd.read_parquet(raw_path)
    total = int(len(lib))
    keep = lib.key.notna() & lib.smiles.notna()
    if sources is not None:
        keep &= lib.source.isin(list(sources))
    lib = lib[keep].reset_index(drop=True)
    refs = overlay_refs(lib)
    smiles_of_key = dict(zip(lib.key, lib.smiles))
    info = dict(sources=sorted(sources) if sources is not None else 'all', file_spectra=total,
                library_spectra=int(len(lib)), library_structures=int(lib.key.nunique()),
                searchable_spectra=int(len(refs['row'])), structures_in_train=int(lib.loc[lib.in_train, 'key'].nunique()),
                structures_outside_train=int(lib.loc[~lib.in_train, 'key'].nunique()))
    return lib, refs, smiles_of_key, info


def overlay_cell(root, comp, input_root, lib_max, sample_ids, promote_fn, key_fn, depth):
    """The notebook step: reads submission.csv, rewrites it with the promotions, writes xlib_promotions.json. Returns
    the report. Raises on any problem before submission.csv is replaced (the caller keeps the list as it was).
    promote_fn, key_fn and depth are promote.py's xlib_promote, xlib_metric_key_fn() and XLIB_DEPTH (the cell pastes
    promote.py before this file and passes them in)."""
    import glob
    import pandas as pd
    t0 = time.time()

    def find(pattern):
        hits = sorted(glob.glob(os.path.join(str(input_root), '**', pattern), recursive=True), key=len)
        if not hits:
            raise FileNotFoundError(pattern)
        return hits[0]
    raw_path = find('casmi26-r0-xlib/xlib/xlib_raw.parquet')
    lib, refs, smiles_of_key, info = overlay_load(raw_path)
    q = pd.read_parquet(os.path.join(str(comp), 'test.parquet'),
                        columns=['molecule_id', 'ionization_mode', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    q['molecule_id'] = q.molecule_id.astype(str)
    props = overlay_search(q, refs, OVERLAY_K)
    sub_path = os.path.join(str(root), 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'] and sub.molecule_id.tolist() == list(sample_ids)
    lists = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id, sub.smiles)}
    lm = {str(m): float(v) for m, v in (lib_max or {}).items()}
    new, recs = promote_fn(lists, props, lm, OVERLAY_T, OVERLAY_GATE, key_fn, smiles_of_key, depth)
    for r in recs:
        row = lib.iloc[r.pop('row')]
        r.update(source=row['source'], record_id=row['record_id'], licence=row['licence'], in_train=bool(row['in_train']))
    out = pd.DataFrame({'molecule_id': sub.molecule_id, 'smiles': [';'.join(new[m]) for m in sub.molecule_id]})
    assert out.smiles.str.split(';').map(len).between(1, depth).all()
    assert out.smiles.str.split(';').map(lambda a: all(bool(s) for s in a) and len(set(a)) == len(a)).all()
    changed = int(sum(a != b for a, b in zip(out.smiles, sub.smiles)))
    rep = dict(status='applied', mode='overlay', threshold=OVERLAY_T, min_peaks=OVERLAY_K, gate=OVERLAY_GATE,
               lib_max_molecules=len(lm), **info, molecules=len(sub), molecules_with_proposal=len(props),
               proposals_above_threshold=int(sum(p['score'] >= OVERLAY_T for p in props.values())),
               promotions=len(recs), lists_changed=changed,
               inserted=sum(r['action'] == 'inserted' for r in recs),
               moved=sum(r['action'].startswith('moved') for r in recs),
               already_rank1=sum(r['action'] == 'already_rank1' for r in recs),
               promoted_in_train=sum(bool(r['in_train']) for r in recs),
               seconds=round(time.time() - t0, 1), library=raw_path, records=recs)
    tmp = sub_path + '.xlib.tmp'
    out.to_csv(tmp, index=False)
    with open(os.path.join(str(root), 'xlib_promotions.json'), 'w') as f:
        json.dump(rep, f, indent=1, default=str)
    os.replace(tmp, sub_path)
    return rep
