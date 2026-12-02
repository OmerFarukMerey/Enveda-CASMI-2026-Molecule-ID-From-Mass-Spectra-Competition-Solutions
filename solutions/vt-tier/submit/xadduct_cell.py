"""Last notebook cell: ExtLib rescue where the 0.512 overlay abstains (neutral-mass search, precursor peaks stripped).

Rule and offline evidence: ../EXPERIMENTS.md, "2026-12-02: diagnostic A" (3 correct / 1 wrong rescues on 250 timsTOF NPs,
no vh3 harm). For each molecule whose list the deployed overlay would NOT have promoted (no reference at cosine >= 0.80
with >= 4 matched peaks inside the precursor window, or the frozen engine's library_max >= 0.90 shield), search the same
references (ExtLib A without NIST rows, MassBank harmonized without the CASMI subset) by neutral mass, strip peaks within
0.02 Da of each side's precursor and protonated/deprotonated ion, and promote the best match with cosine >= 0.80, >= 4
matched peaks and a 15 ppm exact-mass gate to rank 1 (previous leader to rank 2). Any error keeps the submission as it is.
Reference loading and cosine follow ishankarnick's `_apex_extlib_overlay` (Apache 2.0).
"""
import glob as _xr_glob
import json as _xr_json
import os as _xr_os
import time as _xr_time
import traceback as _xr_tb

import numpy as _xr_np
import pandas as _xr_pd

_XR_TAU, _XR_K, _XR_PPM, _XR_STRIP = 0.80, 4, 15.0, 0.02
_XR_LIB_TAU = 0.90
_XR_DELTA = {
    '[M+H]+': 1.007276, '[M-H]-': -1.007276, '[M+Na]+': 22.989218, '[M+K]+': 38.963158, '[M+NH4]+': 18.033823,
    '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+CHO2]-': 44.998201, '[M+Cl]-': 34.969402,
    '[M-H2O+H]+': -17.003289, '[M+CH3COO]-': 59.013851,
}
_XR_POS = frozenset({'[M+H]+', '[M+NH4]+', '[M-H2O+H]+'})
_XR_NEG = frozenset({'[M-H]-', '[M+CH2O2-H]-', '[M+HCOO]-', '[M+CHO2]-', '[M+CH3COO]-', '[M+Cl]-'})


def _xr_compatible(qa, ra):
    if qa and ra and qa == ra:
        return True
    if (qa in _XR_POS and ra in _XR_POS) or (qa in _XR_NEG and ra in _XR_NEG):
        return True
    if (not qa or qa == '[M+H]+') and (not ra or ra == '[M+H]+'):
        return True
    return (not qa or qa == '[M-H]-') and (not ra or ra == '[M-H]-')


def _xr_cosine(qm, qi, rm, ri, tol=0.015):
    if len(qm) == 0 or len(rm) == 0:
        return 0.0, 0
    qa, ra = _xr_np.sqrt(qi), _xr_np.sqrt(ri)
    qa = qa / (_xr_np.linalg.norm(qa) + 1e-12)
    ra = ra / (_xr_np.linalg.norm(ra) + 1e-12)
    j0 = _xr_np.searchsorted(rm, qm - tol, 'left')
    j1 = _xr_np.searchsorted(rm, qm + tol, 'right')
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


def _xr_strip(mz, it, prec, nm):
    drop = _xr_np.zeros(len(mz), bool)
    for x in (prec, nm + 1.007276, nm - 1.007276):
        drop |= _xr_np.abs(mz - x) <= _XR_STRIP
    return mz[~drop], it[~drop]


def _xr_valid(p):
    return 'sample_submission' not in p.replace('\\', '/').split('/')


def _xr_refs(inp):
    """(mode, precursor, smiles, adduct, neutral mass) and sorted peaks, as the deployed overlay loads them."""
    refs, spec = [], []
    meta = sorted([p for p in _xr_glob.glob(inp + '/**/ext_meta.parquet', recursive=True) if _xr_valid(p)], key=len)
    mzs = sorted([p for p in _xr_glob.glob(inp + '/**/ext_mz.npy', recursive=True) if _xr_valid(p)], key=len)
    ins = sorted([p for p in _xr_glob.glob(inp + '/**/ext_in.npy', recursive=True) if _xr_valid(p)], key=len)
    if meta and mzs and ins:
        df = _xr_pd.read_parquet(meta[0])
        mz_all, in_all = _xr_np.load(mzs[0], mmap_mode='r'), _xr_np.load(ins[0], mmap_mode='r')
        keep = ~df['source_library'].astype(str).str.contains('NIST', case=False, na=False).values
        for idx in _xr_np.flatnonzero(keep):
            row = df.iloc[idx]
            mode = 1 if 'pos' in str(row['ionization_mode']).lower() else -1
            m, i = _xr_np.asarray(mz_all[idx], _xr_np.float64), _xr_np.asarray(in_all[idx], _xr_np.float64)
            ok = (m > 0) & (i > 0)
            m, i = m[ok], i[ok]
            if len(m) < 3:
                continue
            o = _xr_np.argsort(m)
            adduct, prec = str(row['adduct']), float(row['precursor_mz'])
            refs.append((mode, prec, str(row['normalized_smiles']), adduct, prec - _XR_DELTA.get(adduct, 1.007276 * mode)))
            spec.append((m[o], i[o]))
    mb = sorted([p for p in _xr_glob.glob(inp + '/**/spectra.parquet', recursive=True) if _xr_valid(p)],
                key=lambda p: ('massbank' not in p.lower(), len(p)))
    if mb and 'massbank' in mb[0].lower():
        df = _xr_pd.read_parquet(mb[0], columns=['smiles', 'exact_mass', 'ion_mode', 'mzs', 'intensities', 'is_casmi_subset'])
        df = df[(~df.is_casmi_subset.astype(bool)) & df.smiles.notna()]
        for row in df.itertuples(index=False):
            mode = 1 if 'pos' in str(row.ion_mode).lower() else -1
            m, i = _xr_np.asarray(row.mzs, _xr_np.float64), _xr_np.asarray(row.intensities, _xr_np.float64)
            ok = (m > 0) & (i > 0)
            m, i = m[ok], i[ok]
            if len(m) < 3:
                continue
            o = _xr_np.argsort(m)
            refs.append((mode, float(row.exact_mass) + 1.007276 * mode, str(row.smiles),
                         '[M+H]+' if mode == 1 else '[M-H]-', float(row.exact_mass)))
            spec.append((m[o], i[o]))
    return refs, spec


def _xr_run(work, inp):
    t0 = _xr_time.monotonic()
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt
    RDLogger.DisableLog('rdApp.*')
    taut = rdMolStandardize.TautomerEnumerator()
    k14_cache, mw_cache = {}, {}

    def k14(smi):
        if smi not in k14_cache:
            try:
                mol = Chem.MolFromSmiles(smi)
                k14_cache[smi] = Chem.MolToInchiKey(taut.Canonicalize(mol))[:14] if mol is not None else ''
            except Exception:
                k14_cache[smi] = ''
        return k14_cache[smi]

    def mw(smi):
        if smi not in mw_cache:
            try:
                mol = Chem.MolFromSmiles(smi)
                mw_cache[smi] = float(CalcExactMolWt(mol)) if mol is not None else None
            except Exception:
                mw_cache[smi] = None
        return mw_cache[smi]

    sub_path = _xr_os.path.join(work, 'submission.csv')
    sub = _xr_pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    tests = sorted((p for p in _xr_glob.glob(inp + '/**/test.parquet', recursive=True) if _xr_valid(p)),
                   key=lambda p: ('mass-spectra' not in p.lower(), len(p)))
    te = _xr_pd.read_parquet(tests[0])
    queries = {}
    for r in te.itertuples(index=False):
        m = _xr_np.asarray(r.ms2_mzs, _xr_np.float64)
        it = _xr_np.asarray(r.ms2_normalized_intensities, _xr_np.float64)
        prec = float(r.precursor_mz)
        mode = 1 if 'pos' in str(getattr(r, 'ionization_mode', 'positive')).lower() else -1
        adduct = str(getattr(r, 'adduct', ''))
        ok = (m > 0) & (it > 0) & (m <= prec + 0.5)
        o = _xr_np.argsort(m[ok])
        queries.setdefault(str(r.molecule_id), []).append(dict(
            mz=m[ok][o], it=it[ok][o], prec=prec, mode=mode, adduct=adduct, nm=prec - _XR_DELTA.get(adduct, 1.007276 * mode)))
    lib_max = {}
    ev = _xr_os.path.join(work, 'frozen_candidate_evidence.parquet')
    if _xr_os.path.exists(ev):
        e = _xr_pd.read_parquet(ev, columns=['molecule_id', 'library_max'])
        lib_max = {str(k): float(v) for k, v in e.groupby('molecule_id', sort=False).library_max.max().items()}
    refs, spec = _xr_refs(inp)
    if not refs:
        print('[xadduct] no references; submission unchanged')
        return
    prec_order = _xr_np.argsort([r[1] for r in refs], kind='stable')
    prec_index = _xr_np.array([refs[i][1] for i in prec_order])
    nm_order = _xr_np.argsort([r[4] for r in refs], kind='stable')
    nm_index = _xr_np.array([refs[i][4] for i in nm_order])

    def deployed_promotes(qs):
        best = (0.0, None, 0.0)
        for q in qs:
            tol = q['prec'] * 10e-6 + 0.002
            lo, hi = _xr_np.searchsorted(prec_index, q['prec'] - tol, 'left'), _xr_np.searchsorted(prec_index, q['prec'] + tol, 'right')
            for ri in prec_order[lo:hi]:
                if refs[ri][0] != q['mode']:
                    continue
                cos, n = _xr_cosine(q['mz'], q['it'], *spec[ri])
                if n >= _XR_K and cos > best[0]:
                    best = (cos, refs[ri][2], q['nm'])
        if best[1] is None or best[0] < _XR_TAU:
            return False
        w = mw(best[1])
        return not (w is not None and best[2] > 0 and abs(w - best[2]) / best[2] > _XR_PPM * 1e-6)

    def rescue(qs):
        best = (0.0, None, None)
        for q in qs:
            qm, qit = _xr_strip(q['mz'], q['it'], q['prec'], q['nm'])
            tol = q['nm'] * 12e-6 + 0.002
            lo, hi = _xr_np.searchsorted(nm_index, q['nm'] - tol, 'left'), _xr_np.searchsorted(nm_index, q['nm'] + tol, 'right')
            for ri in nm_order[lo:hi]:
                ref = refs[ri]
                if ref[0] != q['mode'] or not _xr_compatible(q['adduct'], ref[3]):
                    continue
                rm, rit = _xr_strip(*spec[ri], ref[1], ref[4])
                cos, n = _xr_cosine(qm, qit, rm, rit)
                if n < _XR_K or cos < _XR_TAU or cos <= best[0]:
                    continue
                w = mw(ref[2])
                if w is None or abs(w - q['nm']) / q['nm'] > _XR_PPM * 1e-6:
                    continue
                best = (cos, ref[2], q['adduct'] + ' vs ' + ref[3])
        return best

    out, log = [], []
    for mid, smiles_str in zip(sub['molecule_id'].astype(str), sub['smiles'].astype(str)):
        smis = [s for s in smiles_str.split(';') if s]
        qs = queries.get(mid, [])
        if not smis or not qs or lib_max.get(mid, 0.0) >= _XR_LIB_TAU or deployed_promotes(qs):
            out.append(smiles_str)
            continue
        cos, smi, how = rescue(qs)
        if smi is None:
            out.append(smiles_str)
            continue
        key = k14(smi)
        keys = [k14(s) for s in smis]
        if key and keys[0] == key:
            out.append(smiles_str)
            continue
        new = ([smi] + [s for s, k in zip(smis, keys) if k != key and s != smi])[:25]
        out.append(';'.join(new))
        log.append(dict(molecule_id=mid, cos=round(cos, 4), adducts=how, was_rank=keys.index(key) + 1 if key in keys else 0))
    res = sub.copy()
    res['smiles'] = out
    assert len(res) == len(sub)
    assert res['smiles'].str.split(';').map(len).between(1, 25).all()
    assert res['smiles'].str.split(';').map(lambda a: all(a) and len(set(a)) == len(a)).all()
    tmp = _xr_os.path.join(work, 'submission.xadduct.tmp.csv')
    res.to_csv(tmp, index=False)
    _xr_os.replace(tmp, sub_path)
    audit = dict(molecules=len(sub), rescues=len(log), elapsed_s=round(_xr_time.monotonic() - t0, 1), moves=log)
    with open(_xr_os.path.join(work, 'xadduct_audit.json'), 'w') as f:
        _xr_json.dump(audit, f, indent=2)
    print(f"[xadduct] {len(log)} rank-1 rescues in {audit['elapsed_s']} s")


if 'ROOT' in globals() and 'INPUT' in globals():
    try:
        _xr_run(str(ROOT), str(INPUT))  # noqa: F821 (notebook globals)
    except Exception:
        _xr_tb.print_exc()
        print('[xadduct] failed; submission unchanged')
