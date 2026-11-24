"""VH3 export cell, right after the VT cell: keep everything VT's merge needs so variants can be replayed offline (replay_vt.py).

Writes to /kaggle/working/vh/: sub_k_vt.csv (submission.csv after VT), tower.csv (the lists VT read: submission_before_vt.csv),
vt_lists.json (the runner's record per molecule: tier candidates with s, fz, prior, pc, nb, the neural scorers' raw scores and
the state before the neural re-order, tower_keys, tower_fz, fz_mean, fz_sd, n_window), vt_strat.json (written by the patched VT
cell: the stratum flag), vt_npx.json (NPX p_np and 'in an NP table' for every candidate SMILES; the model that the NPX stage trained
in this run), vt_settings.json (VT_RULE, VT_CFG, switches).
"""
try:
    import json as _ex_j, shutil as _ex_sh
    from pathlib import Path as _EP
    _ex_w = _EP('/kaggle/working')
    vh_snap('k_vt')
    for _src, _dst in (('vt_lists.json', 'vt_lists.json'), ('submission_before_vt.csv', 'tower.csv')):
        if (_ex_w / _src).is_file():
            _ex_sh.copy2(_ex_w / _src, VH_OUT / _dst)
    _ex_set = dict(VT_RULE=VT_RULE, VT_CFG=VT_CFG, VH_VT_FOLD0_ONLY=VH_VT_FOLD0_ONLY, VH_H3_TIER=VH_H3_TIER, VH_CLEAN_MAIN=VH_CLEAN_MAIN,
                   VH_LP_FILE=VH_LP_FILE, vt_cfg_hook=globals().get('VH_VT_CFG'))
    (VH_OUT / 'vt_settings.json').write_text(_ex_j.dumps(_ex_set, indent=1, default=str))
    if 'VH_NPX' in globals() and (VH_OUT / 'vt_lists.json').is_file():
        import numpy as _ex_np
        _npx_model, _npx_feats, _npx_table = VH_NPX
        _R = _ex_j.load(open(VH_OUT / 'vt_lists.json'))
        _smi = sorted({s for d in _R.values() for s in d['smiles']})
        _F = {s: _npx_feats(s) for s in _smi}
        _ok = [s for s in _smi if _F[s] is not None]
        _p = _npx_model.predict_proba(_ex_np.stack([_F[s] for s in _ok]))[:, 1] if _ok else []
        _tab = {s: (k in _npx_table) for d in _R.values() for s, k in zip(d['smiles'], d['keys'])}
        (VH_OUT / 'vt_npx.json').write_text(_ex_j.dumps(dict(p=dict(zip(_ok, map(float, _p))), in_table=_tab), separators=(',', ':')))
        print('[vh] NPX scored', len(_ok), 'of', len(_smi), 'tier candidates', flush=True)
    else:
        print('[vh] NPX model or vt_lists.json missing: no NPX logits exported', flush=True)
except Exception as _ex_e:
    print('[vh] export failed:', repr(_ex_e)[:400], flush=True)
