"""ExtLib rank-1 conflict rule: offline replay of the 0.512 overlay's rank-1 pick on enveda-np-examples (2026-12-02).

Pre-registration and result: ../EXPERIMENTS.md, section "2026-12-02: ExtLib rank-1 conflict rule".
Inputs: data/raw/train.parquet, taeyangg4/casmi26-extlib-gnps-full, samartalwar/casmi-2026-spectral-library-massbankharmonized.
Usage: python extlib_conflict.py step1   (label-free counts)   |   python extlib_conflict.py step2   (labelled evaluation)
Outputs (pair cache, step1.json, step2.json) go to scratch/extlib_conflict/ at the repo root.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from paths import DATA, REPO, dataset_file  # noqa: E402

RDLogger.DisableLog('rdApp.*')
EXTLIB = 'taeyangg4/casmi26-extlib-gnps-full'
MASSBANK = 'samartalwar/casmi-2026-spectral-library-massbankharmonized'
OUT = REPO / 'scratch/extlib_conflict'
TAU, K_PEAKS, MAX_PPM, LEAK_COS = 0.80, 4, 15.0, 0.995
ADDUCT_DELTA = {
    '[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M+NH4]+': 18.033823,
    '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+CHO2]-': 44.998201, '[M+Cl]-': 34.969402,
    '[M-H2O+H]+': -17.003289, '[M+CH3COO]-': 59.013851,
}
_TAUT = rdMolStandardize.TautomerEnumerator()
_K14, _MW = {}, {}


def to_k14(smi):
    if smi not in _K14:
        try:
            mol = Chem.MolFromSmiles(smi)
            _K14[smi] = Chem.MolToInchiKey(_TAUT.Canonicalize(mol))[:14] if mol is not None else ''
        except Exception:
            _K14[smi] = ''
    return _K14[smi]


def exact_mw(smi):
    if smi not in _MW:
        try:
            mol = Chem.MolFromSmiles(smi)
            _MW[smi] = float(CalcExactMolWt(mol)) if mol is not None else None
        except Exception:
            _MW[smi] = None
    return _MW[smi]


def calc_cosine(qm, qi, rm, ri, tol=0.015):
    """Byte-for-byte logic of the deployed overlay's calc_cosine."""
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = np.sqrt(qi), np.sqrt(ri)
    qa = qa / (np.linalg.norm(qa) + 1e-12)
    ra = ra / (np.linalg.norm(ra) + 1e-12)
    j0 = np.searchsorted(rm, qm - tol, 'left')
    j1 = np.searchsorted(rm, qm + tol, 'right')
    pairs = [(qa[i] * ra[j], i, j) for i in range(len(qm)) for j in range(j0[i], j1[i])]
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    ui, uj, s, n = set(), set(), 0.0, 0
    for p, i, j in pairs:
        if i in ui or j in uj:
            continue
        ui.add(i)
        uj.add(j)
        s += p
        n += 1
    return float(s), n


def load_refs():
    refs = []  # (mode, precursor m/z, smiles, adduct, neutral mass)
    spec = []
    meta = pd.read_parquet(dataset_file(EXTLIB, 'ext_meta.parquet'))
    mz_all = np.load(dataset_file(EXTLIB, 'ext_mz.npy'), mmap_mode='r')
    in_all = np.load(dataset_file(EXTLIB, 'ext_in.npy'), mmap_mode='r')
    nist = meta['source_library'].astype(str).str.contains('NIST', case=False, na=False)
    print(f'source A rows {len(meta)}, NIST rows dropped {int(nist.sum())}')
    for idx in np.flatnonzero(~nist.values):
        row = meta.iloc[idx]
        mode = 1 if 'pos' in str(row['ionization_mode']).lower() else -1
        mz_p, it_p = np.asarray(mz_all[idx], np.float64), np.asarray(in_all[idx], np.float64)
        ok = (mz_p > 0) & (it_p > 0)
        mz_p, it_p = mz_p[ok], it_p[ok]
        if len(mz_p) < 3:
            continue
        o = np.argsort(mz_p)
        adduct = str(row['adduct'])
        prec = float(row['precursor_mz'])
        refs.append((mode, prec, str(row['normalized_smiles']), adduct, prec - ADDUCT_DELTA.get(adduct, 1.007276 * mode)))
        spec.append((mz_p[o], it_p[o]))
    b = pd.read_parquet(dataset_file(MASSBANK, 'spectra.parquet'),
                        columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
    b = b[(~b.is_casmi_subset.astype(bool)) & b.smiles.notna()]
    for row in b.itertuples(index=False):
        mode = 1 if 'pos' in str(row.ion_mode).lower() else -1
        mz_p, it_p = np.asarray(row.mzs, np.float64), np.asarray(row.intensities, np.float64)
        ok = (mz_p > 0) & (it_p > 0)
        mz_p, it_p = mz_p[ok], it_p[ok]
        if len(mz_p) < 3:
            continue
        o = np.argsort(mz_p)
        refs.append((mode, float(row.exact_mass) + 1.007276 * mode, str(row.smiles), '[M+H]+' if mode == 1 else '[M-H]-',
                     float(row.exact_mass)))
        spec.append((mz_p[o], it_p[o]))
    order = np.argsort([r[1] for r in refs], kind='stable')
    refs = [refs[i] for i in order]
    spec = [spec[i] for i in order]
    print(f'references {len(refs)}')
    return refs, spec


def build_queries(frame, key):
    """Overlay queries (deployed preprocessing) from a frame with spectra columns; `key` names the molecule column."""
    queries = []
    for r in frame.itertuples(index=False):
        m, it = np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64)
        prec = float(r.precursor_mz)
        mode = 1 if 'pos' in str(r.ionization_mode).lower() else -1
        ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
        m, it = m[ok], it[ok]
        o = np.argsort(m)
        queries.append(dict(mol=getattr(r, key), mz=m[o], it=it[o], prec=prec, mode=mode, adduct=str(r.adduct),
                            nm=prec - ADDUCT_DELTA.get(str(r.adduct), 1.007276 * mode)))
    return queries


def load_panel():
    t = pq.read_table(DATA / 'raw/train.parquet', filters=[('ingest_lib', '=', 'enveda-np-examples')],
                      columns=['normalized_smiles', 'ionization_mode', 'adduct', 'precursor_mz',
                               'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
    t['key'] = [to_k14(s) for s in t.normalized_smiles]
    queries = build_queries(t, 'key')
    print(f'panel spectra {len(queries)}, molecules {t.key.nunique()}')
    return queries


def all_pairs(queries, refs, spec, name='pairs'):
    """Every (query, reference) pair the deployed loop visits, in its visiting order, with n >= K."""
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f'{name}.parquet'
    if cache.exists():
        return pd.read_parquet(cache)
    index = np.array([r[1] for r in refs])
    rows = []
    for qi, q in enumerate(queries):
        tol = q['prec'] * 10e-6 + 0.002
        lo, hi = np.searchsorted(index, q['prec'] - tol, 'left'), np.searchsorted(index, q['prec'] + tol, 'right')
        for ri in range(lo, hi):
            if refs[ri][0] != q['mode']:
                continue
            cos, n = calc_cosine(q['mz'], q['it'], *spec[ri])
            if n >= K_PEAKS:
                rows.append((qi, ri, cos, n))
        if qi % 200 == 0:
            print(f'  queries {qi}/{len(queries)}, pairs {len(rows)}', flush=True)
    df = pd.DataFrame(rows, columns=['q', 'r', 'cos', 'n'])
    df.to_parquet(cache)
    return df


def picks(pairs, queries, refs, use_q=None, drop_truth=False):
    """OLD and NEW pick per molecule (keys; '' = no promotion)."""
    out = {}
    pairs = pairs.copy()
    pairs['mol'] = [queries[q]['mol'] for q in pairs.q]
    pairs['k'] = [to_k14(refs[r][2]) for r in pairs.r]
    if use_q is not None:
        pairs = pairs[pairs.q.isin(use_q)]
    if drop_truth:
        pairs = pairs[pairs.k != pairs.mol]
    for mol, g in pairs.groupby('mol', sort=False):
        g = g.sort_values(['q', 'r'], kind='stable')  # deployed visiting order: queries, then references by precursor
        best = g.iloc[int(np.argmax(g.cos.values))]  # first maximum = deployed strict '>' update
        old = ''
        if best.cos >= TAU:
            mw = exact_mw(refs[best.r][2])
            nm = queries[best.q]['nm']
            if not (mw is not None and nm > 0 and abs(mw - nm) / nm > MAX_PPM * 1e-6):
                old = best.k
        new = old
        n_e = 0
        if old:
            s = g.groupby(['k', 'q']).cos.max().unstack(fill_value=0.0)  # s(q, k): rows k, cols q
            elig = []
            for k, row in s.iterrows():
                if not k or row.max() < TAU:
                    continue
                gk = g[g.k == k]
                bk = gk.iloc[int(np.argmax(gk.cos.values))]
                mw = exact_mw(refs[bk.r][2])
                nm = queries[bk.q]['nm']
                if mw is not None and nm > 0 and abs(mw - nm) / nm > MAX_PPM * 1e-6:
                    continue
                elig.append(k)
            n_e = len(elig)
            if n_e >= 2:
                sub = s.loc[elig]
                common = sub.columns[(sub > 0).all(axis=0)]
                if len(common) >= 2:
                    new = sub[common].mean(axis=1).idxmax()
        out[mol] = dict(old=old, new=new, n_elig=n_e)
    return out


def main(step):
    queries = load_panel()
    refs, spec = load_refs()
    pairs = all_pairs(queries, refs, spec)
    leak = set(pairs.r[(pairs.cos >= LEAK_COS)].tolist())
    print(f'pairs {len(pairs)}; leak guard removes {len(leak)} reference spectra')
    pairs = pairs[~pairs.r.isin(leak)]
    mols = sorted({q['mol'] for q in queries})
    res = picks(pairs, queries, refs)
    conflict = sum(v['n_elig'] >= 2 for v in res.values())
    promoted = sum(bool(v['old']) for v in res.values())
    changed = [m for m, v in res.items() if v['new'] != v['old']]
    print(f'STEP1 molecules {len(mols)}, promotions {promoted}, |E|>=2 {conflict}, picks changed {len(changed)}')
    summary = dict(molecules=len(mols), promotions=promoted, conflicts=conflict, changed=len(changed), leak_refs=len(leak))
    if step == 'step1':
        (OUT / 'step1.json').write_text(json.dumps(summary, indent=2))
        return
    d = np.array([float(res.get(m, {}).get('new') == m) - float(res.get(m, {}).get('old') == m) for m in mols])
    wins, losses = int((d > 0).sum()), int((d < 0).sum())
    rng = np.random.default_rng(0)
    boot = d[rng.integers(0, len(d), (10000, len(d)))].mean(axis=1)
    lb90 = float(np.quantile(boot, 0.05))
    old_right = sum(res.get(m, {}).get('old') == m for m in mols)
    new_right = sum(res.get(m, {}).get('new') == m for m in mols)
    neg = picks(pairs, queries, refs, drop_truth=True)
    neg_changed = sum(v['new'] != v['old'] for v in neg.values())
    neg_prom = sum(bool(v['old']) for v in neg.values())
    thin = []
    for seed in range(5):
        r2 = np.random.default_rng(seed)
        by = {}
        for qi, q in enumerate(queries):
            by.setdefault(q['mol'], []).append(qi)
        keep = [i for v in by.values() for i in (r2.choice(v, 3, replace=False) if len(v) > 3 else v)]
        rt = picks(pairs, queries, refs, use_q=keep)
        dt = [float(rt.get(m, {}).get('new') == m) - float(rt.get(m, {}).get('old') == m) for m in mols]
        thin.append(dict(seed=seed, changed=sum(v['new'] != v['old'] for v in rt.values()),
                         wins=int(sum(x > 0 for x in dt)), losses=int(sum(x < 0 for x in dt))))
    gates = dict(net_ge3=wins - losses >= 3, lb90_gt0=lb90 > 0, net_minus_top_ge1=wins - 1 - losses >= 1)
    summary.update(old_right=int(old_right), new_right=int(new_right), wins=wins, losses=losses,
                   mean_dRR1=float(d.mean()), lb90=lb90, rminus_promotions=neg_prom, rminus_changed=neg_changed,
                   thin3=thin, gates=gates, PASS=all(gates.values()))
    for m in changed:
        print(f'  changed {m}: old {res[m]["old"]} new {res[m]["new"]} |E|={res[m]["n_elig"]}')
    print(json.dumps(summary, indent=2))
    (OUT / 'step2.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'step1')
