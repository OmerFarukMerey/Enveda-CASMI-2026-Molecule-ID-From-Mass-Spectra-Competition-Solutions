"""VH3 pre-flight cell: abort in the first minutes if an engine would skip a molecule or a later cell would find an input missing.

vh2's checks unchanged (no RDKit here, masses and metric keys come embedded in VH_SEL): ids of test.parquet == ids of
sample_submission.csv; every adduct has a neutral-mass rule; >= 1 peak per spectrum; target within 10 ppm of the answer; the nphard
answer in the COCONUT part of the pool; >= 1 pool structure within 10 ppm and >= 1 engine-2 structure within 30 ppm of the target
(run 1 of vh1 died after 3 h in "Engine 2 did not cover all active molecules"). New for vh3: every input of the VT cell and of the
H3 cell must be on disk, so a missing file costs minutes, not the 5 hours before the VT cell runs.
"""
import hashlib as _pf_hash, json as _pf_json


def vh_input_file(root, source, name):
    """Find one file in a named Kaggle mount, never in another input with the same basename."""
    kind, ref = source
    mounts = [root / kind / ref]
    if kind in ('datasets', 'notebooks'):   # legacy dataset and notebook-output mounts
        mounts += [root / ref, root / ref.rsplit('/', 1)[-1]]
    for mount in mounts:
        hits = sorted(p for p in mount.rglob(name) if p.is_file())
        if len(hits) > 1:
            raise ValueError(f'VH pre-flight: ambiguous {source}/{name}: {hits}')
        if hits:
            return hits[0]
    raise FileNotFoundError(f'VH pre-flight: {source}/{name}')


def vh_check_prior(tier_dir, prior_path, report_path, selection_sha):
    """Reject a prior built on different tier rows or, for noH, a different hold-out panel."""
    import numpy as np
    rows = len(np.load(tier_dir / 'vt_mass.npy', mmap_mode='r', allow_pickle=False))
    shape = np.load(prior_path, mmap_mode='r', allow_pickle=False).shape
    if shape != (rows,):
        raise ValueError(f'VH pre-flight: {prior_path.name} has shape {shape}, expected {(rows,)}')
    if report_path is not None:
        manifest_sha = _pf_hash.sha256((tier_dir / 'MANIFEST.json').read_bytes()).hexdigest()
        report = _pf_json.loads(report_path.read_text())
        if report['tier_rows'] != rows or report['merge_manifest_sha256'] != manifest_sha:
            raise ValueError('VH pre-flight: prior was generated for a different merge manifest')
        if prior_path.name == 'vt_lp_noH.npy' and report['selection_sha256'] != selection_sha:
            raise ValueError('VH pre-flight: noH prior was generated for a different hold-out panel')


if 'VH_COMP' in globals() and 'VH_OUT' in globals():
    import numpy as _pf_np, pandas as _pf_pd
    _te = _pf_pd.read_parquet(VH_COMP / 'test.parquet'); _ss = _pf_pd.read_csv(VH_COMP / 'sample_submission.csv', dtype=str)
    _an = _pf_pd.read_csv(VH_OUT / 'answers.csv', dtype=str).set_index('molecule_id')
    _pm_path = sorted(INPUT.rglob('pool_meta.parquet'), key=lambda p: len(str(p)))[0]
    _pm = _pf_pd.read_parquet(_pm_path, columns=['key', 'mass', 'src'])
    _pmass = _pf_np.sort(_pm['mass'].to_numpy(dtype=float)); _coco = set(_pm.loc[_pm['src'] >= 2, 'key'])
    # engine 2's own pool masses (COCONUT / PubChemLite capped at 1,300 Da, ChEBI / LIPID MAPS): >= 1 within 30 ppm is required
    _e2 = []
    for _n in ('coco_mass.npy', 'bio_mass.npy', 'pubchemlite_mass.npy'):
        _h = sorted(INPUT.rglob(_n), key=lambda p: len(str(p)))
        assert _h, 'VH pre-flight: ' + _n + ' not found'
        _e2.append(_pf_np.load(_h[0]))
    _e2 = _pf_np.sort(_pf_np.concatenate(_e2)); _e2 = _e2[_pf_np.isfinite(_e2)]
    assert _te.precursor_mz.max() <= VH_SEL['max_precursor'], ('precursor above the passing envelope', _te.precursor_mz.max())
    _bad = []
    assert set(_te.molecule_id.astype(str)) == set(_ss.molecule_id) == set(_an.index), 'VH pre-flight: id sets differ'
    assert _te.adduct.isin(list(VH_ADDUCT_DELTA)).all(), sorted(set(_te.adduct) - set(VH_ADDUCT_DELTA))
    assert (_te.ms2_mzs.map(len) > 0).all(), 'VH pre-flight: empty spectrum'
    for _mid, _sub in _te.groupby('molecule_id'):
        _nm = (_sub.precursor_mz - _sub.adduct.map(VH_ADDUCT_DELTA)).to_numpy(dtype=float)
        _t = float(_pf_np.median(_nm)); _ik = _an.inchikey14[_mid]; _true = float(VH_SEL['mass'][_ik])
        _ppm = abs(_t - _true) / _true * 1e6
        _n10 = int(_pf_np.searchsorted(_pmass, _t * (1 + 1e-5)) - _pf_np.searchsorted(_pmass, _t * (1 - 1e-5)))
        _key = VH_SEL['mkey'].get(_ik, _ik)    # metric key, embedded at build time (only where it differs from the InChIKey-14)
        _w30 = int(_pf_np.searchsorted(_e2, _t * (1 + 3e-5)) - _pf_np.searchsorted(_e2, _t * (1 - 3e-5)))
        _np_need = _an.group[_mid] == 'nphard'
        if not (_ppm <= 10.0 and _n10 >= 1 and _w30 >= 1 and _t <= VH_SEL['max_target'] and (not _np_need or _key in _coco or _an.inchikey14[_mid] in _coco)):
            _bad.append(dict(mid=_mid, group=_an.group[_mid], ppm=round(_ppm, 1), pool10=_n10, eng2_w30=_w30, target=round(_t, 3), coconut=_key in _coco or _an.inchikey14[_mid] in _coco))
    import glob as _pf_g
    _vh_tier_source = __TIER_SOURCE__
    _vh_lp_source = __LP_SOURCE__
    VH_VT_DIR = vh_input_file(INPUT, _vh_tier_source, 'vt_tfmask.npy').parent
    VH_LP_PATH = vh_input_file(INPUT, _vh_lp_source, VH_LP_FILE)
    _vt_files = ['vt_mass.npy', 'vt_off.npy', 'vt_smiles.npy', 'vt_pc.npy', 'vt_npar.npy', 'vt_tf_names.json']
    if VH_H3_TIER == 'poolhit':
        _vt_files += ['vt_poolhit_prod.npy', 'vt_poolhit_parent.npy', 'vt_poolhit_tf.npy']
    assert all((VH_VT_DIR / n).is_file() for n in _vt_files), f'VH pre-flight: incomplete tier at {VH_VT_DIR}'
    _vt_report = vh_input_file(INPUT, _vh_lp_source, 'vt_prior_report.json') if _vh_lp_source[0] == 'notebooks' else None
    vh_check_prior(VH_VT_DIR, VH_LP_PATH, _vt_report, __SELECTION_SHA256__)
    _vt_need = ['casmi26-scorer-v2-model/**/final_model.pt', 'casmi-scorer-x1full/**/final_model.pt',
                'casmi26-v3-models/**/ranker_0.pkl', 'fpnet_fold0.pt']
    _vt_missing = [n for n in _vt_need if not _pf_g.glob('/kaggle/input/**/' + n, recursive=True)]
    assert not _vt_missing, f'VH pre-flight: VT inputs missing: {_vt_missing}'
    assert VH_H3_TIER in ('off', 'poolhit'), VH_H3_TIER
    print('[vh] pre-flight:', len(_te.molecule_id.unique()), 'molecules,', len(_te), 'spectra, failures', len(_bad), flush=True)
    assert not _bad, f'VH pre-flight failed: {_bad[:10]}'
