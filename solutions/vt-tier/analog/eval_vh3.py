"""Evaluate analog rankers through V66AG's VT agreement on the vh3 run's 420 held-out molecules.

Pre-registration and result: ../EXPERIMENTS.md, "WS1". Analog candidates come from the library without the 420 answers;
FP features from fpnet_fold0 in both slots; the agreement is V66AG's `_vt_agree` replayed with the harness's verbatim VT
merge and vh3's own VT_RULE. Arms: BASE (vh3 final lists), PUB (published analog_ranker3.txt), OWN (our ranker) and
OWN-T (OWN with the dump keyed by the tautomer-canonical metric key).
Usage: python eval_vh3.py [--own scratch/analog/own_ranker.txt]
"""
from __future__ import annotations

import argparse
import json
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

import common as C
from train_rows import BITS, fp_logits

sys.path.insert(0, str(C.HERE.parent / 'harness'))
from extlib_conflict import to_k14  # noqa: E402  (tautomer-canonical metric key)
from vt_merge import merge  # noqa: E402

VH = C.REPO / 'scratch/vt-tier/own/vh'
OUT = C.REPO / 'scratch/analog'
FEATS = C.ac.FEATS + C.ac.FP_FEATS
AGREE_W, AGREE_MIN_PRED, AGREE_DIRECT_TAU, DUMP_K = 0.5, -1.0, 0.80, 200


def lists(name):
    return {m: [t for t in s.split(';') if t] for m, s in pd.read_csv(VH / name, dtype=str, keep_default_na=False).values}


def vh3_features(lib_name='train'):
    path = OUT / ('vh3_feats.parquet' if lib_name == 'train' else f'vh3_feats_{lib_name}.parquet')
    if path.exists():
        return pd.read_parquet(path)
    ans = pd.read_csv(VH / 'answers.csv')
    lib = C.without(C.load_library() if lib_name == 'train' else C.load_extended_library(), ans.inchikey14)
    te = pd.read_parquet(VH / 'test.parquet')
    logits = fp_logits(te, 'vh3')
    bits = np.load(BITS)
    frames, cache = [], {}
    for mid, sub in te.groupby('molecule_id', sort=False):
        dm, f = C.query_features(lib, C.qspecs_of(sub), frag_cache=cache)
        if f is None:
            continue
        z = logits.get(str(mid))
        f = C.ac.add_fp_features(f, z[0] if z else None, z[1] if z else None, bits)
        frames.append(f.assign(molecule_id=mid, direct=dm))
    out = pd.concat(frames, ignore_index=True)
    out['path_code'] = out.path_code.astype(str)
    out.to_parquet(path)
    return out


def dumps(feats: pd.DataFrame, model_path, taut=False):
    model = lgb.Booster(model_file=str(model_path))
    f = feats.copy()
    f['path_code'] = pd.Categorical(f.path_code, categories=C.ac.PATH_CODES)
    f['pred'] = model.predict(f[FEATS])
    out = {}
    for mid, g in f.groupby('molecule_id', sort=False):
        top = g.sort_values('pred', ascending=False).drop_duplicates('ik14').head(DUMP_K)
        keys = [to_k14(s) for s in top.smiles] if taut else list(top.ik14)
        cands = {}
        for k, p in zip(keys, top.pred):
            if k and k not in cands:
                cands[k] = float(p)
        out[mid] = dict(direct=float(g.direct.iloc[0]), cands=cands)
    return out


def agree(A, R, before, final, rule):
    new, audit = {}, {'outside': 0, 'agree': 0, 'top1': 0}
    for mid, cur in final.items():
        d, a, b = R.get(mid), A.get(mid), before.get(mid)
        new[mid] = cur
        if d is None or a is None or b is None or a['direct'] >= AGREE_DIRECT_TAU or not d.get('smiles'):
            continue
        if merge(b[:25], d, rule) != cur:
            audit['outside'] += 1
            continue

        def bonus(k):
            p = a['cands'].get(k)
            return AGREE_W * (1 + max(-3.0, min(3.0, p)) / 3) if (p is not None and p >= AGREE_MIN_PRED) else 0.0

        bon = [bonus(k) for k in d['keys']]
        if not any(bon):
            continue
        s2 = [s + x for s, x in zip(d['s'], bon)]
        order = sorted(range(len(s2)), key=lambda i: -s2[i])
        d2 = dict(d, smiles=[d['smiles'][i] for i in order], keys=[d['keys'][i] for i in order], s=[s2[i] for i in order])
        m = merge(b[:25], d2, rule)
        audit['agree'] += 1
        audit['top1'] += m[0] != cur[0]
        new[mid] = m
    return new, audit


def agree_outside(A, R, before, cur_lists, rule, stratum):
    """RP: outside VT's stratum, merge only the VT candidates the analog dump supports (with V66AG's bonus)."""
    new, audit = dict(cur_lists), {'eligible': 0, 'merged': 0, 'top1': 0}
    for mid, cur in cur_lists.items():
        d, a, b = R.get(mid), A.get(mid), before.get(mid)
        if mid in stratum or d is None or a is None or b is None or a['direct'] >= AGREE_DIRECT_TAU or not d.get('smiles'):
            continue
        audit['eligible'] += 1
        keep = []
        for i, k in enumerate(d['keys']):
            p = a['cands'].get(k)
            if p is not None and p >= AGREE_MIN_PRED:
                keep.append((d['s'][i] + AGREE_W * (1 + max(-3.0, min(3.0, p)) / 3), i))
        if not keep:
            continue
        keep.sort(key=lambda t: -t[0])
        d2 = dict(d, smiles=[d['smiles'][i] for _, i in keep], keys=[d['keys'][i] for _, i in keep],
                  s=[s for s, _ in keep])
        m = merge(b[:25], d2, rule)
        if m != cur:
            audit['merged'] += 1
            audit['top1'] += m[0] != cur[0]
        new[mid] = m
    return new, audit


def rr(lst, truth):
    for i, s in enumerate(lst[:25]):
        if to_k14(s) == truth:
            return 1.0 / (i + 1)
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--own', default=str(OUT / 'own_ranker.txt'))
    ap.add_argument('--lib', default='train', choices=['train', 'ext'])
    a = ap.parse_args()
    feats = vh3_features()
    ans = pd.read_csv(VH / 'answers.csv')
    truth = {m: to_k14(s) for m, s in zip(ans.molecule_id, ans.smiles)}
    group = dict(zip(ans.molecule_id, ans.group))
    R = json.load(open(VH / 'vt_lists.json'))
    rule = json.load(open(VH / 'vt_settings.json'))['VT_RULE']
    before, final = lists('sub_j1_h3_after.csv'), lists('sub_k_vt.csv')
    arms = {'BASE': (final, {})}
    arms['PUB'] = agree(dumps(feats, C.HERE / 'analog_ranker3.txt'), R, before, final, rule)
    if C.Path(a.own).exists():
        arms['OWN'] = agree(dumps(feats, a.own), R, before, final, rule)
        arms['OWN-T'] = agree(dumps(feats, a.own, taut=True), R, before, final, rule)
        stratum = set(json.load(open(VH / 'vt_strat.json')))
        arms['OWN-RP'] = agree_outside(dumps(feats, a.own), R, before, arms['OWN'][0], rule, stratum)
    if a.lib == 'ext':
        arms['EXT'] = agree(dumps(vh3_features('ext'), a.own), R, before, final, rule)
    mids = list(ans.molecule_id)
    rrs = {k: np.array([rr(v[0][m], truth[m]) for m in mids]) for k, v in arms.items()}
    g = np.array([group[m] for m in mids])
    table = {k: {grp: round(float(v[g == grp].mean()), 4) for grp in sorted(set(g))} | {'all': round(float(v.mean()), 4)}
             for k, v in rrs.items()}
    rep = dict(mrr=table, audit={k: v[1] for k, v in arms.items()})
    base = rrs['BASE']
    for k in rrs:
        if k != 'BASE':
            d = rrs[k] - base
            rep[f'{k}_vs_BASE'] = dict(wins=int((d > 0).sum()), losses=int((d < 0).sum()), delta=round(float(d.mean()), 4))
    if 'OWN' in rrs:
        pub_up = rrs['PUB'] > base
        kept = int(((rrs['OWN'] >= rrs['PUB']) & pub_up).sum())
        rep['gate_reproduction'] = dict(pub_improved=int(pub_up.sum()), own_kept=kept,
                                        kept_share=round(kept / max(1, int(pub_up.sum())), 3),
                                        mrr_own_minus_pub=round(float(rrs['OWN'].mean() - rrs['PUB'].mean()), 4))
        dt = rrs['OWN-T'] - rrs['OWN']
        rep['gate_tautomer'] = dict(delta=round(float(dt.mean()), 4), wins=int((dt > 0).sum()), losses=int((dt < 0).sum()),
                                    right_leaders_lost=int(((rrs['OWN'] == 1) & (rrs['OWN-T'] < 1)).sum()))
        d = rrs['OWN-RP'] - rrs['OWN']
        h3 = g == 'h3'
        smi = dict(zip(ans.molecule_id, ans.smiles))
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        up = [m for m, x in zip(mids, d) if x > 0]
        scaf = {MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smi[m])) for m in up}
        cal = float(d[~h3].sum() + d[h3].sum() / 6.32)
        lost = int(((rrs['OWN'] == 1) & (rrs['OWN-RP'] < 1) & ~h3).sum())
        rep['gate_rp'] = dict(calibrated_net_rr=round(cal, 3), raw_net_rr=round(float(d.sum()), 3), improved=len(up),
                              scaffolds=len(scaf), losses=int((d < 0).sum()), right_nonh3_leaders_lost=lost,
                              improved_groups=[group[m] for m in up],
                              PASS=cal >= 1.0 and len(up) >= 3 and len(scaf) >= 2 and int((d < 0).sum()) <= len(up) / 3
                              and lost == 0)
    if 'EXT' in rrs:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
        de = rrs['EXT'] - rrs['OWN']
        smi = dict(zip(ans.molecule_id, ans.smiles))
        up = [m for m, x in zip(mids, de) if x > 0]
        scaf = {MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smi[m])) for m in up}
        rep['gate_ext'] = dict(improved=len(up), scaffolds=len(scaf), losses=int((de < 0).sum()),
                               delta=round(float(de.mean()), 4), improved_groups=[group[m] for m in up],
                               PASS=len(up) >= 3 and len(scaf) >= 2 and int((de < 0).sum()) == 0)
    print(json.dumps(rep, indent=2))
    (OUT / f'eval_vh3{"" if a.lib == "train" else "_" + a.lib}.json').write_text(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
