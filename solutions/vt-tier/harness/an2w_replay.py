"""AN2W offline replay: the analog dump's top 5 structures into ranks 2-6 of weak-group lists, rank 1 untouched.

Pre-registration: ../EXPERIMENTS.md, "AN2W". Panel = the vh3 run's 420 held-out molecules (answers removed from the
analog library). Base = vh3 final lists after V66AG's agreement with the published analog ranker (eval_vh3 arm PUB, what
the deployed stack runs). Weak group proxy = vh3's VT stratum (`vt_strat.json`, the 'restpos' stratum the weak group is
built from). Eligible: in the stratum, analog direct < 0.80, a non-empty dump. Action: the dump's top 5 structures by the
published ranker, minus rank 1's metric key, enter at ranks 2-6 (same-key copies removed from the tail), list cut to 25.
Gate as RP: calibrated net RR (non-h3 ΔRR + h3 ΔRR / 6.32) >= +1.0; >= 3 improved from >= 2 answer scaffolds;
losses <= improved / 3.
Usage: python an2w_replay.py   ->   scratch/analog/an2w_replay.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'analog'))
import eval_vh3 as E  # noqa: E402
from extlib_conflict import to_k14  # noqa: E402

TOPN, SLOT0 = 5, 1          # insert at list positions 1..5 (ranks 2-6)


def top_smiles(feats: pd.DataFrame, model_path):
    model = lgb.Booster(model_file=str(model_path))
    f = feats.copy()
    f['path_code'] = pd.Categorical(f.path_code, categories=E.C.ac.PATH_CODES)
    f['pred'] = model.predict(f[E.FEATS])
    out = {}
    for mid, g in f.groupby('molecule_id', sort=False):
        top = g.sort_values('pred', ascending=False).drop_duplicates('ik14').head(TOPN)
        out[mid] = dict(direct=float(g.direct.iloc[0]), smiles=list(top.smiles))
    return out


def an2w(cur_lists, T, stratum):
    new, audit = dict(cur_lists), {'eligible': 0, 'changed': 0, 'inserted': 0}
    for mid, L in cur_lists.items():
        t = T.get(mid)
        if mid not in stratum or t is None or t['direct'] >= E.AGREE_DIRECT_TAU or not t['smiles'] or not L:
            continue
        audit['eligible'] += 1
        k1 = to_k14(L[0])
        add, seen = [], {k1}
        for s in t['smiles']:
            k = to_k14(s)
            if k and k not in seen:
                add.append((s, k))
                seen.add(k)
        if not add:
            continue
        keys = {k for _, k in add}
        tail = [s for s in L[1:] if to_k14(s) not in keys]
        m = ([L[0]] + [s for s, _ in add] + tail)[:25]
        assert m[0] == L[0]
        if m != L:
            audit['changed'] += 1
            audit['inserted'] += sum(s not in L for s, _ in add)
        new[mid] = m
    return new, audit


def main():
    feats = E.vh3_features()
    ans = pd.read_csv(E.VH / 'answers.csv')
    truth = {m: to_k14(s) for m, s in zip(ans.molecule_id, ans.smiles)}
    group = dict(zip(ans.molecule_id, ans.group))
    smi = dict(zip(ans.molecule_id, ans.smiles))
    R = json.load(open(E.VH / 'vt_lists.json'))
    rule = json.load(open(E.VH / 'vt_settings.json'))['VT_RULE']
    before, final = E.lists('sub_j1_h3_after.csv'), E.lists('sub_k_vt.csv')
    ranker = E.C.HERE / 'analog_ranker3.txt'
    base, _ = E.agree(E.dumps(feats, ranker), R, before, final, rule)
    stratum = set(json.load(open(E.VH / 'vt_strat.json')))
    new, audit = an2w(base, top_smiles(feats, ranker), stratum)
    mids = list(ans.molecule_id)
    b = np.array([E.rr(base[m], truth[m]) for m in mids])
    n = np.array([E.rr(new[m], truth[m]) for m in mids])
    d = n - b
    h3 = np.array([group[m] == 'h3' for m in mids])
    up = [m for m, x in zip(mids, d) if x > 0]
    scaf = {MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smi[m])) for m in up}
    cal = float(d[~h3].sum() + d[h3].sum() / 6.32)
    losses = int((d < 0).sum())
    rep = dict(audit=audit, stratum=len(stratum), mrr_base=round(float(b.mean()), 4), mrr_an2w=round(float(n.mean()), 4),
               raw_net_rr=round(float(d.sum()), 3), calibrated_net_rr=round(cal, 3), improved=len(up), scaffolds=len(scaf),
               losses=losses, loss_groups=[group[m] for m, x in zip(mids, d) if x < 0],
               improved_detail=[dict(mol=m, group=group[m], before=round(float(b[i]), 3), after=round(float(n[i]), 3))
                                for i, m in enumerate(mids) if d[i] > 0],
               lost_rr=round(float(d[d < 0].sum()), 3),
               PASS=cal >= 1.0 and len(up) >= 3 and len(scaf) >= 2 and losses <= len(up) / 3)
    print(json.dumps(rep, indent=2))
    (E.OUT / 'an2w_replay.json').write_text(json.dumps(rep, indent=2))


if __name__ == '__main__':
    main()
