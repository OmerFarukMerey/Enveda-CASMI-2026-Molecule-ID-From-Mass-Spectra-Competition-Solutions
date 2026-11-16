"""In-test molecular-network rerank N-1c (switch network_rerank=n1c): candidates that resemble the leading candidates of a molecule's spectral neighbours in the same test set move up.

Our implementation of the public fork line's N-1c cell (analyticaobscura/casmi-2026), rule and constants fixed in
solutions/fusion-v4n/EXPERIMENTS.md, 2026-11-16, "In-test network rerank N-1c ... pre-registered":
  spectra   per molecule and adduct ([M+H]+, [M-H]- only): the molecule's spectra merged; peaks below the median
            precursor - 1.5 Da; each spectrum scaled to its base peak; m/z rounded to 0.01, the maximum per bin; the 120
            strongest bins; square-root weights scaled to unit length
  edges     two molecules are neighbours when, on an adduct both have, the modified cosine (peak pairs within 0.0101 Da
            at offset 0 or at the precursor difference, greedy by descending (product, i, j)) is >= TAU over >= 6 pairs;
            the edge weight is the best such score
  rerank    for a list with neighbours and more than one entry: N_i = sum over neighbours of w^4 * sum over the
            neighbour's first 5 candidates of p_j * Tanimoto(candidate i, j) (Morgan radius 2, 2,048 bits; p_j
            proportional to 1 / rank); new order by z(-log rank) + LAM * z(N), stable; neighbours' lists are read before
            any list changes
build_r0.py pastes this file into an outer cell after the MIDX final layer (base cell 15) and before the
external-library step; r0/n1c_replay.py and the tests import it. numpy, pandas, RDKit (installed by the notebook's stage 0).
"""
import json
import os
import time

N1C_LAM = 0.25
N1C_TAU = 0.6
N1C_MIN_PAIRS = 6
N1C_ADDUCTS = ('[M+H]+', '[M-H]-')
N1C_PREC_CUT = 1.5
N1C_TOP_BINS = 120
N1C_TOL = 0.0101
N1C_NEIGHBOUR_TOP = 5
N1C_DEPTH = 25


def n1c_spectra(test):
    """{molecule_id: {adduct: (m/z bins sorted, unit sqrt weights, median precursor)}} from test rows (molecule_id,
    adduct, precursor_mz, ms2_mzs, ms2_normalized_intensities)."""
    import numpy as np
    import pandas as pd
    out = {}
    t = test.assign(_m=test.molecule_id.astype(str))
    for (m, ad), g in t.groupby(['_m', 'adduct'], sort=True):
        if str(ad) not in N1C_ADDUCTS:
            continue
        prec = float(np.median(pd.to_numeric(g.precursor_mz, errors='coerce')))
        mz = np.concatenate([np.asarray(x, dtype=np.float64) for x in g.ms2_mzs])
        it = np.concatenate([np.asarray(x, dtype=np.float64) / max(float(np.max(x)) if len(x) else 1.0, 1e-9)
                             for x in g.ms2_normalized_intensities])
        keep = mz < prec - N1C_PREC_CUT
        mz, it = mz[keep], it[keep]
        if not len(mz):
            continue
        u, inv = np.unique(np.round(mz, 2), return_inverse=True)
        w = np.zeros(len(u))
        np.maximum.at(w, inv, it)
        o = np.argsort(-w, kind='quicksort')[:N1C_TOP_BINS]
        u, w = u[o], np.sqrt(w[o])
        oo = np.argsort(u, kind='stable')
        out.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], prec)
    return out


def n1c_modified_cosine(a, b, tol=N1C_TOL):
    """Greedy modified cosine of two merged spectra (bins, weights, precursor); (score, pairs)."""
    import numpy as np
    (ma, wa, pa), (mb, wb, pb) = a, b
    if len(ma) == 0 or len(mb) == 0:
        return 0.0, 0
    pis, pjs = [], []
    for off in (0.0, pa - pb):
        lo = np.searchsorted(mb, ma - off - tol, 'left')
        hi = np.searchsorted(mb, ma - off + tol, 'right')
        cnt = hi - lo
        if cnt.sum():
            pis.append(np.repeat(np.arange(len(ma)), cnt))
            pjs.append(np.concatenate([np.arange(x, y) for x, y in zip(lo, hi) if y > x]))
    if not pis:
        return 0.0, 0
    pi, pj = np.concatenate(pis), np.concatenate(pjs)
    pv = wa[pi] * wb[pj]
    o = np.lexsort((-pj, -pi, -pv))
    u1 = np.zeros(len(ma), bool); u2 = np.zeros(len(mb), bool)
    s, n = 0.0, 0
    for q in o:
        i, j = pi[q], pj[q]
        if u1[i] or u2[j]:
            continue
        u1[i] = True; u2[j] = True; s += float(pv[q]); n += 1
    return s, n


def n1c_edges(spectra, tau=N1C_TAU, min_pairs=N1C_MIN_PAIRS):
    """{molecule_id: [(neighbour, weight)]}: pairs over shared adducts with score >= tau over >= min_pairs pairs."""
    ids = sorted(spectra)
    edges = {}
    for x in range(len(ids)):
        sx = spectra[ids[x]]
        for y in range(x + 1, len(ids)):
            sy = spectra[ids[y]]
            best = None
            for ad in sorted(set(sx) & set(sy)):
                s, n = n1c_modified_cosine(sx[ad], sy[ad])
                if n >= min_pairs and s >= tau and (best is None or s > best):
                    best = s
            if best is not None:
                edges.setdefault(ids[x], []).append((ids[y], best))
                edges.setdefault(ids[y], []).append((ids[x], best))
    return edges


def n1c_rerank(lists, edges, lam=N1C_LAM, fp_fn=None, sim_fn=None):
    """lists {mid: [smiles]} (read only); returns (new lists, changed, top1_changed). fp_fn(smiles) -> fingerprint or
    None, sim_fn(fp, fp) -> Tanimoto; default RDKit Morgan radius 2, 2,048 bits."""
    import numpy as np
    if fp_fn is None or sim_fn is None:
        fp_fn, sim_fn = n1c_fingerprints()
    z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
    new, changed, top1 = {}, 0, 0
    for m, full in lists.items():
        lst = list(full)[:N1C_DEPTH]
        nb = edges.get(m, [])
        if not nb or len(lst) <= 1:
            new[m] = list(full)
            continue
        base = -np.log(np.arange(1, len(lst) + 1))
        score = np.zeros(len(lst))
        for b, w in nb:
            lb = list(lists.get(b, []))[:N1C_NEIGHBOUR_TOP]
            p = 1 / np.arange(1, len(lb) + 1)
            p = p / p.sum() if len(lb) else p
            jf = [(fp_fn(j), pp) for j, pp in zip(lb, p)]
            for i, c in enumerate(lst):
                fi = fp_fn(c)
                if fi is None:
                    continue
                score[i] += w ** 4 * sum(pp * sim_fn(fi, fj) for fj, pp in jf if fj is not None)
        o = np.argsort(-(z(base) + lam * z(score)), kind='stable')
        out = [lst[i] for i in o]
        if out != lst:
            changed += 1
            top1 += out[0] != lst[0]
        new[m] = out
    return new, changed, top1


def n1c_fingerprints():
    """(fp_fn, sim_fn): cached RDKit Morgan radius 2, 2,048-bit fingerprints and their Tanimoto similarity."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.*')
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    cache = {}

    def fp(s):
        if s not in cache:
            m = Chem.MolFromSmiles(s)
            cache[s] = gen.GetFingerprint(m) if m is not None else None
        return cache[s]
    return fp, DataStructs.TanimotoSimilarity


def n1c_cell(root, comp, sample_ids, lam=N1C_LAM):
    """The notebook step: reads submission.csv and COMP/test.parquet, rewrites submission.csv, writes n1c_report.json.
    Raises on any problem before submission.csv is replaced (the caller keeps the list as it was)."""
    import pandas as pd
    t0 = time.time()
    sub_path = os.path.join(str(root), 'submission.csv')
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'] and sub.molecule_id.tolist() == list(sample_ids)
    test = pd.read_parquet(os.path.join(str(comp), 'test.parquet'),
                           columns=['molecule_id', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'])
    lists = {m: [x for x in s.split(';') if x] for m, s in zip(sub.molecule_id.astype(str), sub.smiles)}
    spectra = n1c_spectra(test[test.molecule_id.astype(str).isin(set(lists))])
    edges = n1c_edges(spectra)
    new, changed, top1 = n1c_rerank(lists, edges, lam)
    out = pd.DataFrame({'molecule_id': sub.molecule_id, 'smiles': [';'.join(new[m]) for m in sub.molecule_id.astype(str)]})
    assert all(sorted(a.split(';')) == sorted(b.split(';')) for a, b in zip(out.smiles, sub.smiles)), 'N-1c changed a candidate set'
    rep = dict(status='applied', lam=lam, tau=N1C_TAU, min_pairs=N1C_MIN_PAIRS, molecules=len(lists),
               with_spectra=len(spectra), with_neighbours=len(edges), edges=sum(len(v) for v in edges.values()) // 2,
               lists_changed=changed, top1_changed=top1, seconds=round(time.time() - t0, 1))
    tmp = sub_path + '.n1c.tmp'
    out.to_csv(tmp, index=False)
    with open(os.path.join(str(root), 'n1c_report.json'), 'w') as f:
        json.dump(rep, f, indent=1)
    os.replace(tmp, sub_path)
    return rep
