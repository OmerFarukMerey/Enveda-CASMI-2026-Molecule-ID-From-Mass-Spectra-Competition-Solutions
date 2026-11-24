"""VH3 H3 cell, placed right before the VT cell: make the pipeline "never have found" each H3 truth and let VT find it.

(a) every H3 truth is removed by metric key (tautomer-canonical InChIKey-14) from every list of submission.csv; snapshots
    j0_h3_before and j1_h3_after bracket the removal. After it, V0 on H3 is 0 by construction.
(b) VT's run-time pool-key exclusion drops the H3 keys (env VH_H3_KEYS, read by the patched vt_core.init_worker), and, with
    VH_H3_TIER == 'poolhit', the H3 truths' tier rows are added as an EXTRA tier (vh3_h3_tier.py; VT_CFG['EXTRA'] through
    the patched VH_VT_CFG hook). With 'off' the tier cannot contain the truth: H3 then measures harm only (V0 floor).
Also exports the switches the patched runner reads: VH_VT_FOLD0_ONLY.
"""
import json as _h3j, os as _h3os
# __H3_TIER_MODULE__
if 'VH_OUT' in globals() and 'VH_H3_TIER' in globals():
    import numpy as _h3np, pandas as _h3pd
    from pathlib import Path as _H3P
    from rdkit import Chem as _H3C, RDLogger as _H3L
    from rdkit.Chem.MolStandardize import rdMolStandardize as _H3S
    _H3L.DisableLog('rdApp.*')
    _h3_taut, _h3_cache = _H3S.TautomerEnumerator(), {}

    def _h3_key(s):
        if s not in _h3_cache:
            try:
                m = _H3C.MolFromSmiles(s)
                _h3_cache[s] = _H3C.MolToInchiKey(_h3_taut.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                _h3_cache[s] = None
        return _h3_cache[s]
    _h3_ans = _h3pd.read_csv(VH_OUT / 'answers.csv', dtype=str)
    _h3_truth = {r.molecule_id: _h3_key(r.smiles) for r in _h3_ans.itertuples()}
    _h3_mid = {m: k for m, k, g in zip(_h3_ans.molecule_id, _h3_ans.inchikey14, _h3_ans.group) if g == 'h3'}
    assert all(_h3_truth[m] for m in _h3_mid), 'an H3 truth without a metric key'
    _h3_keys = sorted({_h3_truth[m] for m in _h3_mid})
    _h3os.environ['VH_VT_FOLD0_ONLY'] = '1' if VH_VT_FOLD0_ONLY else '0'
    _h3os.environ['VH_H3_KEYS'] = str(VH_OUT / 'h3_keys.json')
    (VH_OUT / 'h3_keys.json').write_text(_h3j.dumps(_h3_keys))
    vh_snap('j0_h3_before')
    _h3_w = globals().get('VH_WORK', '/kaggle/working')            # VH_WORK only for the local test
    _h3_sub = _h3pd.read_csv(f'{_h3_w}/submission.csv', dtype=str, keep_default_na=False)
    _h3_new, _h3_hit = [], 0
    for _m, _x in zip(_h3_sub.molecule_id, _h3_sub.smiles):
        if _m in _h3_mid:
            _L = [t for t in _x.split(';') if t]
            _K = [_h3_key(t) for t in _L]
            _h3_hit += _h3_truth[_m] in _K
            _x = ';'.join(t for t, k in zip(_L, _K) if k != _h3_truth[_m])
            assert _x, ('H3 list emptied', _m)
        _h3_new.append(_x)
    _h3_sub['smiles'] = _h3_new
    _h3_sub.to_csv(f'{_h3_w}/submission.csv.h3_tmp', index=False)
    _h3os.replace(f'{_h3_w}/submission.csv.h3_tmp', f'{_h3_w}/submission.csv')
    vh_snap('j1_h3_after')
    _h3_audit = dict(h3_molecules=len(_h3_mid), h3_keys=len(_h3_keys), lists_that_held_the_truth=int(_h3_hit), tier=VH_H3_TIER)
    if VH_H3_TIER == 'poolhit' and _h3_mid:
        _f = lambda n: sorted(INPUT.rglob(n), key=lambda p: len(str(p)))[0]
        _pm = _h3pd.read_parquet(_f('pool_meta.parquet'), columns=['key', 'smiles', 'mass'])
        _ph = {n: _h3np.load(_f(f'vt_poolhit_{n}.npy')) for n in ('prod', 'parent', 'tf')}
        _vdir = _f('vt_tfmask.npy').parent
        _lpm = route_lp_medians(_h3np.load(_vdir / 'vt_tfmask.npy', mmap_mode='r'), _h3np.load(_f(VH_LP_FILE), mmap_mode='r'))
        _arr, _a2 = build_h3_tier(_pm['key'].values, _pm['smiles'].values, _pm['mass'].values, _ph['prod'], _ph['parent'], _ph['tf'],
                                  set(_h3_keys), {k for k in _h3_truth.values() if k}, _lpm)
        _mass_f, _lp_f = write_h3_tier(VH_OUT / 'h3_tier', _arr)
        VH_VT_CFG = {'EXTRA': [[str(_mass_f), str(_lp_f)]]}
        _h3_audit.update(_a2, lp_route_median=[round(float(v), 3) for v in _lpm])
        print('[vh] H3 tier rows', _a2['rows'], 'of', len(_h3_keys), 'truths', flush=True)
    (VH_OUT / 'h3_audit.json').write_text(_h3j.dumps(_h3_audit, indent=1))
    print('[vh] H3 audit', _h3j.dumps({k: v for k, v in _h3_audit.items() if k != 'lp_route_median'})[:600], flush=True)
