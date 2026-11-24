"""VH3 scoring cell: MRR@25 and top-1 per group for every stage snapshot, VT's output (k_vt) included.

The metric key is the InChIKey-14 after RDKit tautomer canonicalisation, as vh2. Snapshots a..i are the pipeline stages (vh2's);
j0_h3_before / j1_h3_after bracket the removal of the H3 truths, k_vt is the list after the VT cell. On group h3 the stages up to
j0 still hold the truth (the pool marks it) and only j1 and k_vt are meaningful; j1 is 0 by construction.
"""
try:
    import time as _sc_t
    if _sc_t.time() - float(globals().get('NB_T0', _sc_t.time())) > 8.0 * 3600:
        raise TimeoutError('session past 8.0 h: scoring skipped, lists are saved')
    import csv as _sc_csv, json as _sc_json
    from pathlib import Path as _SP
    import pandas as _sc_pd
    from rdkit import Chem as _SC, RDLogger as _SL
    from rdkit.Chem.MolStandardize import rdMolStandardize as _SM
    _SL.DisableLog('rdApp.*')
    _te = _SM.TautomerEnumerator(); _kc = {}

    def _sc_key(s):
        if s not in _kc:
            try:
                m = _SC.MolFromSmiles(s)
                _kc[s] = _SC.MolToInchiKey(_te.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                _kc[s] = None
        return _kc[s]
    _ans = _sc_pd.read_csv(VH_OUT / 'answers.csv', dtype=str)
    _truth = {r.molecule_id: _sc_key(r.smiles) for r in _ans.itertuples()}
    _grp = dict(zip(_ans.molecule_id, _ans.group))
    _res = {}
    for _f in [p for p in sorted(VH_OUT.glob('sub_*.csv')) + [_SP('/kaggle/working/submission.csv')] if p.is_file()]:
        _rr = {g: [] for g in sorted(set(_grp.values()))}
        for _r in _sc_csv.DictReader(open(_f, encoding='utf-8')):
            _ks = [_sc_key(x) for x in _r['smiles'].split(';')[:25]]
            _t = _truth.get(_r['molecule_id'])
            _rr[_grp[_r['molecule_id']]].append(1.0 / (_ks.index(_t) + 1) if _t in _ks else 0.0)
        _res[_f.name] = {g: dict(n=len(v), mrr=round(sum(v) / max(1, len(v)), 4), top1=sum(x == 1 for x in v)) for g, v in _rr.items()}
        print('[vh] score', _f.name, _sc_json.dumps(_res[_f.name]), flush=True)
    (VH_OUT / 'scores.json').write_text(_sc_json.dumps(_res, indent=1))
except Exception as _sc_exc:
    print('[vh] scoring failed (lists are saved; score offline):', repr(_sc_exc)[:300], flush=True)
