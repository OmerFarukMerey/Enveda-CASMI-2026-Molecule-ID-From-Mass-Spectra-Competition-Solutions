"""Paired comparison of two R0 validation runs (val_dump.tar.gz each): MRR@25 per class with paired bootstrap CIs,
rank-1 changes and the stage where each first appears; plus stage health against the 12-molecule saved run.

usage: python solutions/fusion-v4n/r0/val_compare.py <dirA> <dirB> <out.json>   (gate items 3 and 4 read its output)
  dirX = an extracted val_dump.tar.gz (val_summary.json, val_ranks.csv, lists, logs)

Item 3 (`paired.final.all`) and item 4 (`rank1.A_right_B_wrong` / `B_right_A_wrong`) are both computed from the in-kernel
rank tables (val_ranks.csv), so they do not depend on a local RDKit. The identity-level extras (`rank1.changed`,
`first_stage`, `engine2_agreement`) need metric keys and are reported as null when no local RDKit is importable.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
sys.path.insert(0, os.path.join(ROOT, 'solutions', 'fusion-v4n'))
from r0 import val_dump as D  # noqa: E402

STAGES = ['engine2', 'merge', 'frozen_fusion', 'frozen_0465', 'V1', 'V2', 'CUSTOM', 'control_V2', 'pre_midx', 'final']
FILES = {n: (p if n != 'final' else 'lists/final_midx.csv', k) for n, p, k in D.LISTS}


def load(d):
    lists = {}
    for n, (p, k) in FILES.items():
        lists[n] = D.read_lists(d, n, p, k)
    lab = pd.read_csv(os.path.join(d, 'val_set', 'val_labels.csv'), dtype=str)
    ranks = pd.read_csv(os.path.join(d, 'val_ranks.csv'), dtype={'molecule_id': str})
    return lists, lab, ranks


def boot(diff, n=2000, seed=0):
    rng = np.random.RandomState(seed)
    diff = np.asarray(diff, float)
    if len(diff) == 0:
        return (None, None)
    idx = rng.randint(0, len(diff), size=(n, len(diff)))
    m = diff[idx].mean(1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def top1_key(L, m):
    x = (L or {}).get(m) or []
    return D.metric_key(x[0]) if x else None


def keys_available():
    """True when a local RDKit computes metric keys; without one, D.metric_key returns None for every SMILES, which
    made two None keys compare equal and reported 0 rank-1 changes (found 2026-11-15 on the candidate pair)."""
    return D.metric_key('CCO') is not None


def rank1_from_ranks(RA, RB):
    """Rank-1 wins and losses of A against B from the in-kernel rank tables (val_ranks.csv, `final` column), which the
    kernel computed with the pinned RDKit: a win is a molecule whose answer A ranks first and B does not, a loss the
    reverse. Returns (gain_ids, loss_ids), sorted."""
    fa, fb = RA['final'].astype(float), RB['final'].astype(float)
    gain = sorted(RA.index[(fa == 1) & (fb != 1)].tolist())
    loss = sorted(RA.index[(fa != 1) & (fb == 1)].tolist())
    return gain, loss


def main(a, b, out):
    LA, lab, RA = load(a)
    LB, labB, RB = load(b)
    assert lab.molecule_id.tolist() == labB.molecule_id.tolist(), 'validation sets differ'
    R = RA.set_index('molecule_id').join(RB.set_index('molecule_id'), rsuffix='_B')
    groups = D.groups_of(lab)
    res = {'paired': {}, 'rank1': {}, 'first_stage': {}}
    for lst in ('final', 'pre_midx', 'CUSTOM', 'V2', 'frozen_0465', 'merge', 'engine2'):
        if lst not in R or lst + '_B' not in R:
            continue
        rra = R[lst].map(lambda r: 1.0 / r if r else 0.0)
        rrb = R[lst + '_B'].map(lambda r: 1.0 / r if r else 0.0)
        tab = {}
        for g, mids in [('all', list(R.index))] + sorted(groups.items()):
            d = (rra[mids] - rrb[mids]).to_numpy()
            lo, hi = boot(d)
            tab[g] = dict(n=len(mids), A=round(float(rra[mids].mean()), 4), B=round(float(rrb[mids].mean()), 4),
                          diff=round(float(d.mean()), 4), ci95=[round(lo, 4), round(hi, 4)],
                          better=int((d > 0).sum()), worse=int((d < 0).sum()))
        res['paired'][lst] = tab
    # rank-1 wins and losses in the final list (gate item 4): from the in-kernel rank tables, never from local keys
    RA_i, RB_i = RA.set_index('molecule_id'), RB.set_index('molecule_id')
    gain, loss = rank1_from_ranks(RA_i, RB_i.loc[RA_i.index])
    have_keys = keys_available()
    if not have_keys:
        print('val_compare: no local RDKit, so metric keys are unavailable: rank-1 identity changes, first stages and '
              'engine-2 agreement are not computed (wins and losses come from val_ranks.csv and are complete)',
              file=sys.stderr)
    fa, fb = LA['final'], LB['final']
    changed = []
    if have_keys:
        for m in lab.molecule_id:
            if top1_key(fa, m) != top1_key(fb, m):
                changed.append(m)
        assert set(gain) <= set(changed) and set(loss) <= set(changed), 'rank tables and lists disagree on rank 1'
    else:
        changed = sorted(set(gain) | set(loss))
    res['rank1'] = dict(changed=len(changed) if have_keys else None, A_right_B_wrong=len(gain), B_right_A_wrong=len(loss),
                        neither=len(changed) - len(gain) - len(loss) if have_keys else None,
                        ids_A_gain=gain, ids_B_gain=loss, source='val_ranks.csv final (in-kernel RDKit)',
                        keys_available=have_keys)
    first = {}
    for m in (changed if have_keys else []):
        st = 'final'
        for s in STAGES:
            if LA.get(s) is None or LB.get(s) is None:
                continue
            if top1_key(LA[s], m) != top1_key(LB[s], m):
                st = s
                break
        first[m] = st
    cnt = {}
    for m, s in first.items():
        kind = 'A_gain' if m in gain else ('B_gain' if m in loss else 'neither')
        cnt.setdefault(s, {}).setdefault(kind, 0)
        cnt[s][kind] += 1
    res['first_stage'] = dict(counts=cnt, per_molecule=first) if have_keys else dict(counts=None, per_molecule=None)
    # engine-2 list agreement (needs metric keys)
    agree, ov10 = [], []
    for m in (lab.molecule_id if have_keys else []):
        ea, eb = (LA['engine2'] or {}).get(m) or [], (LB['engine2'] or {}).get(m) or []
        if ea and eb:
            agree.append(D.metric_key(ea[0]) == D.metric_key(eb[0]))
            ov10.append(len({D.metric_key(x) for x in ea[:10]} & {D.metric_key(x) for x in eb[:10]}) / 10)
    res['engine2_agreement'] = dict(both_nonempty=len(agree) if have_keys else None,
                                    top1_agree=round(float(np.mean(agree)), 4) if agree else None,
                                    overlap10_mean=round(float(np.mean(ov10)), 4) if ov10 else None)
    lists_differ = {s: int(sum((LA[s] or {}).get(m) != (LB[s] or {}).get(m) for m in lab.molecule_id))
                    for s in STAGES if LA.get(s) is not None and LB.get(s) is not None}
    res['lists_differ'] = lists_differ
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'first_stage'}, indent=1)[:6000])
    print(json.dumps(res['first_stage']['counts'], indent=1))


if __name__ == '__main__':
    main(*sys.argv[1:4])
